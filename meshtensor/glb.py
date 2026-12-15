"""Static glTF 2.0 binary (GLB) interchange; see docs/GLB.md for the profile.

Import the active scene as either a shared mesh library or a baked mesh.
It never executes scene code, opens URIs, or decompresses embedded images.
This is a profile reader, not a validator for the entire glTF specification.
"""

from __future__ import annotations

import io
import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

__all__ = ["GLBError", "read_glb", "loads_glb", "write_glb", "validate_glb_metadata",
           "read_glb_scene", "loads_glb_scene", "read_glb_auto", "loads_glb_auto",
           "write_glb_scene", "validate_glb_scene_metadata", "validate_scene_bindings"]


class GLBError(ValueError):
    """Input cannot be represented by the static MeshTensor / GLB profile."""


# Resource limits apply to an individual file, then to the expanded mesh.
_FILE_BYTES = 512 << 20
_JSON_BYTES = 8 << 20
_GEOMETRY_BYTES = 512 << 20
_IMAGE_BYTES = 256 << 20
_MAX_PRIMITIVES = 32_768
_MAX_NODES = 65_536
_ATTR = {
    "POSITION": "positions",
    "NORMAL": "normals",
    "TEXCOORD_0": "uv",
    "COLOR_0": "colors",
    "TANGENT": "tangents",
}
_SHAPES = {
    "positions": (3,), "normals": (3,), "uv": (2,), "colors": (3, 4),
    "tangents": (4,), "indices": (1,),
}
_COMPONENT = {5120: "i1", 5122: "<i2", 5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_EXTENSIONS = {"KHR_materials_clearcoat", "KHR_materials_unlit", "KHR_texture_transform"}
_SIGNATURES = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}
_RESOURCES = ("materials", "textures", "samplers", "images")
_RESERVED = "meshtensor"
_MARKER = "meshtensor_scene"
_EXT_GPU = "EXT_mesh_gpu_instancing"
_COMMON_KEYS = (*_RESOURCES, "extras", "source_scene", "scene_name", "scene_extras",
                "asset_copyright", "asset_extras", "extensionsUsed", "extensionsRequired",
                "omitted")
_INSTANCE_ATTRS = {"TRANSLATION": (3,), "ROTATION": (4,), "SCALE": (3,)}


def _need(ok, why):
    if not ok:
        raise GLBError(why)


def _int(value, what, low=0):
    _need(type(value) is int and low <= value <= 0xFFFFFFFF,
          f"Invalid {what}: expected an integer >= {low}")
    return value


def _list(obj, key):
    value = obj.get(key, [])
    _need(isinstance(value, list), f"{key} must be an array")
    return value


def _dict(value, what):
    _need(isinstance(value, dict), f"{what} must be an object")
    return value


def _item(items, index, what):
    index = _int(index, what)
    _need(index < len(items), f"{what} out of range")
    return _dict(items[index], what)


def _select(obj, *fields):
    return {k: obj[k] for k in fields if k in obj}


def _keys(obj, fields, what):
    unknown = set(obj) - set(fields)
    _need(not unknown, f"Unrepresentable {what} keys: {sorted(unknown, key=str)}")


def _numbers(values, count, name):
    _need(isinstance(values, list) and len(values) == count
          and all(type(x) in (float, int) for x in values), f"Invalid {name}")
    try:
        a = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GLBError(f"Invalid {name}") from exc
    _need(np.isfinite(a).all(), f"Non-finite {name}")
    return a


def _json_pairs(pairs):
    obj = dict(pairs)
    _need(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def _json_bytes(obj):
    # A tiny scene with many instances can replicate large mesh.extras fields.
    # Stop during serialization, instead of first allocating the whole result.
    raw = bytearray()
    encoder = json.JSONEncoder(separators=(",", ":"), allow_nan=False,
                               ensure_ascii=False, sort_keys=True)
    try:
        for piece in encoder.iterencode(obj):
            raw.extend(piece.encode("utf-8"))
            _need(len(raw) <= _JSON_BYTES, "GLB JSON exceeds profile limit")
    except GLBError:
        raise
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise GLBError("Invalid finite JSON metadata") from exc
    return bytes(raw)


def _read_chunks(src, size):
    _need(32 <= size <= _FILE_BYTES, "Unsupported GLB size (limit: 512 MiB)")
    header = src.read(20)
    _need(len(header) == 20, "Truncated GLB header")
    magic, version, total, njson, tag = struct.unpack("<4sIII4s", header)
    _need((magic, version, total, tag) == (b"glTF", 2, size, b"JSON"),
          "Expected GLB 2.0 and an exact file length")
    _need(0 < njson <= min(size - 28, _JSON_BYTES) and njson % 4 == 0,
          "Invalid GLB JSON length")
    try:
        doc = json.loads(src.read(njson).decode("utf-8"), object_pairs_hook=_json_pairs)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise GLBError(f"Invalid GLB JSON: {exc}") from exc
    _dict(doc, "glTF")
    _json_bytes(doc)  # also reject NaN, infinity and unpaired UTF-16 surrogates
    binary_header = src.read(8)
    _need(len(binary_header) == 8, "Missing BIN chunk")
    nbin, tag = struct.unpack("<I4s", binary_header)
    _need(tag == b"BIN\0" and nbin % 4 == 0 and nbin + njson + 28 == total,
          "Expected one aligned BIN chunk and no additional chunks")
    buffers = _list(doc, "buffers")
    _need(len(buffers) == 1, "Need one embedded GLB buffer")
    buf = _dict(buffers[0], "buffer")
    _need("uri" not in buf and not buf.get("extensions"), "External/extended buffers unsupported")
    n = _int(buf.get("byteLength"), "buffer byteLength", 1)
    _need(n <= nbin <= n + 3, "Invalid BIN padding or buffer length")
    raw = src.read(nbin)
    _need(len(raw) == nbin and not any(raw[n:]), "Truncated BIN or nonzero padding")
    return doc, memoryview(raw)[:n]


def _view(doc, binary, index):
    view = _item(_list(doc, "bufferViews"), index, "bufferView")
    _need(_int(view.get("buffer"), "buffer") == 0, "Only embedded buffers supported")
    _need(not view.get("extensions"), "Extended/compressed bufferViews unsupported")
    offset = _int(view.get("byteOffset", 0), "bufferView byteOffset")
    n = _int(view.get("byteLength"), "bufferView byteLength", 1)
    _need(offset + n <= len(binary), "bufferView exceeds BIN")
    return view, offset, n


def _access(doc, binary, index, name):
    acc = _item(_list(doc, "accessors"), index, "accessor")
    _need("sparse" not in acc and not acc.get("extensions"),
          "Sparse/extended accessors unsupported")
    view, offset, size = _view(doc, binary, acc.get("bufferView"))
    count = _int(acc.get("count"), "accessor count", 1)
    typ = _int(acc.get("componentType"), "componentType")
    norm = acc.get("normalized", False)
    _need(type(norm) is bool, "normalized must be a boolean")
    if name == "indices":
        valid = typ in (5121, 5123, 5125) and not norm
        _need("byteStride" not in view, "Strided indices unsupported")
    elif name in _INSTANCE_ATTRS:
        valid = (typ == 5126 and not norm) or (
            name == "ROTATION" and typ in (5120, 5122) and norm)
    else:
        valid = (typ == 5126 and not norm) or (
            name in ("uv", "colors") and typ in (5121, 5123) and norm)
    _need(valid, f"Unsupported {name} component type/normalization")
    dtype = np.dtype(_COMPONENT[typ])
    widths = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    kind = acc.get("type")
    shape = _INSTANCE_ATTRS.get(name, _SHAPES.get(name))
    _need(isinstance(kind, str) and widths.get(kind) in shape,
          f"Invalid accessor shape for {name}")
    width = widths[kind]
    step = width * dtype.itemsize
    stride = _int(view.get("byteStride", step), "stride", step)
    start = _int(acc.get("byteOffset", 0), "accessor byteOffset")
    _need(start % dtype.itemsize == 0 and (offset + start) % dtype.itemsize == 0,
          "Misaligned accessor")
    if name != "indices":
        _need(start % 4 == 0 and stride % 4 == 0 and stride <= 252,
              "Vertex attributes require 4-byte alignment and stride <= 252")
    _need(start + stride * (count - 1) + step <= size, "Accessor exceeds bufferView")
    return np.ndarray((count, width), dtype=dtype, buffer=binary,
                      offset=offset + start, strides=(stride, dtype.itemsize))


def _trs_basis(basis):
    """A glTF node matrix cannot encode shear. Negative scales are legal."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lengths = np.linalg.norm(basis, axis=-2, keepdims=True)
        unit = basis / lengths
        gram = np.swapaxes(unit, -1, -2) @ unit
    _need(np.all(np.abs(gram - np.eye(3)) <= 1e-5),
          "Singular transform or shear cannot be serialized as glTF TRS")
    return unit, lengths[..., 0, :]


def _local(node):
    if "matrix" in node:
        _need(not any(k in node for k in ("translation", "rotation", "scale")),
              "Node has both matrix and TRS")
        mat = _numbers(node["matrix"], 16, "matrix").reshape(4, 4).T
        _need(np.array_equal(mat[3], [0, 0, 0, 1]), "Expected affine matrix")
        _trs_basis(mat[:3, :3])
        return mat
    mat = np.eye(4)
    if "rotation" in node:
        q = _numbers(node["rotation"], 4, "rotation")
        length = np.linalg.norm(q)
        _need(abs(length - 1) <= 1e-4, "Rotation quaternion must be normalized")
        x, y, z, w = q / length
        mat[:3, :3] = [
            [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
        ]
    if "scale" in node:
        scale = _numbers(node["scale"], 3, "scale")
        _need(np.all(scale != 0), "Singular scale cannot be represented")
        mat[:3, :3] *= scale
    if "translation" in node:
        mat[:3, 3] = _numbers(node["translation"], 3, "translation")
    return mat


def _walk(doc, scene, omitted, *, gpu=False):
    nodes, meshes = _list(doc, "nodes"), _list(doc, "meshes")
    roots = _list(scene, "nodes")
    _need(len(roots) <= len(nodes) <= _MAX_NODES, "Too many scene nodes or roots")
    identity = np.eye(4)
    pending = [(i, identity, -1) for i in reversed(roots)]
    seen = set()
    used = set()
    while pending:
        index, parent, parent_id = pending.pop()
        node = _item(nodes, index, "node")
        _need(index not in seen, "Cyclic graph or multiply parented node")
        seen.add(index)
        extensions = _dict(node.get("extensions", {}), "node extensions")
        _need("skin" not in node and "weights" not in node,
              "Skins and morph weights unsupported")
        if extensions:
            _need(gpu and set(extensions) == {_EXT_GPU} and "mesh" in node
                  and _EXT_GPU in _list(doc, "extensionsUsed"),
                  "Unsupported node extension; import EXT_mesh_gpu_instancing as a scene")
        if "camera" in node:
            _item(_list(doc, "cameras"), node["camera"], "camera")
        local = _local(node)
        with np.errstate(invalid="ignore", over="ignore"):
            world = parent @ local
        _need(np.isfinite(world).all(), "Non-finite world transform")
        children = _list(node, "children")
        _need(len(pending) + len(children) + len(seen) <= len(nodes),
              "Cyclic graph or multiply parented node")
        pending.extend((child, world, len(seen)-1) for child in reversed(children))
        mesh = None
        if "mesh" in node:
            mesh = _item(meshes, node["mesh"], "mesh")
            used.add(node["mesh"])
            _need("weights" not in mesh and not mesh.get("extensions"),
                  "Mesh weights/extensions unsupported")
        yield parent_id, node, mesh, local, world
    if len(nodes) != len(seen) or len(meshes) != len(used):
        omitted.add("unused nodes or meshes")


def _instances(doc, scene, omitted):
    for _, node, mesh, _, world in _walk(doc, scene, omitted):
        if mesh is None:
            omitted.add("non-mesh nodes (transforms baked)")
        else:
            yield node, mesh, world


def _transform(part, world):
    if np.array_equal(world, np.eye(4)):
        return
    basis = world[:3, :3]
    sign, _ = np.linalg.slogdet(basis)
    _need(sign in (-1, 1), "Singular transform cannot be baked")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        part["positions"] = (part["positions"] @ basis.T + world[:3, 3]).astype("<f4")
        for key in ("normals", "tangents"):
            if key in part:
                try:
                    matrix = np.linalg.inv(basis) if key == "normals" else basis.T
                except np.linalg.LinAlgError as exc:
                    raise GLBError("Singular transform") from exc
                values = part[key][:, :3] @ matrix
                values /= np.linalg.norm(values, axis=1, keepdims=True)
                part[key][:, :3] = values
        if sign < 0:
            part["indices"][:, [1, 2]] = part["indices"][:, [2, 1]]
            if "tangents" in part:
                part["tangents"][:, 3] *= -1


def _primitive(p, omitted, geometry_only):
    _dict(p, "primitive")
    _need(_int(p.get("mode", 4), "mode") == 4, "Only TRIANGLES supported")
    _need("targets" not in p and not p.get("extensions"),
          "Morph targets and primitive extensions unsupported")
    attrs = _dict(p.get("attributes"), "attributes")
    _need("POSITION" in attrs, "Missing POSITION")
    unknown = set(attrs) - set(_ATTR)
    _need(not unknown or geometry_only, f"Unsupported attributes: {sorted(unknown)}")
    omitted.update(unknown)
    return attrs


def _read_geometry(doc, binary, instances, section, omitted, geometry_only):
    output = {}
    vertices = faces = expanded = 0
    common = None
    for node, mesh, matrix in instances:
        item = _select(node, "name", "extras")
        item.update({"mesh_" + k: v for k, v in _select(mesh, "name", "extras").items()})
        node_id = len(section["nodes"])
        section["nodes"].append(item)
        primitives = _list(mesh, "primitives")
        _need(primitives, "Empty mesh")
        for primitive in primitives:
            _need(len(section["primitives"]) < _MAX_PRIMITIVES, "Too many primitives")
            p = primitive
            attrs = _primitive(p, omitted, geometry_only)
            src = {_ATTR[k]: _access(doc, binary, attrs[k], _ATTR[k])
                   for k in _ATTR if k in attrs}
            layout = {k: v.shape[1] for k, v in src.items()}
            if common is None:
                common = layout
            _need(layout == common, "Primitive vertex attributes must have identical layouts")
            nv = len(src["positions"])
            _need(all(len(v) == nv for v in src.values()), "Inconsistent attribute counts")
            idx = _access(doc, binary, p["indices"], "indices") if "indices" in p else None
            ni = len(idx) if idx is not None else nv
            _need(ni % 3 == 0, "TRIANGLES require triples of indices")
            expanded += 4 * (nv * sum(layout.values()) + ni)
            _need(expanded <= _GEOMETRY_BYTES, "Expanded geometry exceeds 512 MiB")
            part = {}
            for k, values in src.items():
                a = values.astype("<f4", order="C", copy=True)
                if values.dtype.kind == "u":
                    a /= np.iinfo(values.dtype).max
                part[k] = a
            if idx is not None:
                largest = int(idx.max())
                _need(largest < nv and largest < np.iinfo(idx.dtype).max,
                      "Out-of-range or reserved primitive-restart index")
                part["indices"] = idx.astype("<u4", copy=True).reshape(-1, 3)
            else:
                part["indices"] = np.arange(nv, dtype="<u4").reshape(-1, 3)
            _transform(part, matrix)
            part["indices"] += vertices
            for k, a in part.items():
                output.setdefault(k, []).append(a)
            span = dict(vertex_start=vertices, vertex_count=nv, face_start=faces,
                        face_count=ni // 3, node=node_id)
            if "material" in p and not geometry_only:
                span["material"] = p["material"]
            span.update(_select(p, "extras"))
            section["primitives"].append(span)
            vertices += nv
            faces += ni // 3
    _need(output, "No mesh primitives in active scene")
    return {key: chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
            for key, chunks in output.items()}


def _read(source, mode, geometry_only, *, memory=False):
    if memory:
        _need(isinstance(source, bytes), "Expected bytes")
        with io.BytesIO(source) as src:
            doc, binary = _read_chunks(src, len(source))
    else:
        with open(source, "rb") as src:
            doc, binary = _read_chunks(src, os.fstat(src.fileno()).st_size)
    return _decode(doc, binary, geometry_only, mode)


def read_glb(path, *, geometry_only=False):
    """Bake active scene to a static mesh. Review metadata['glb']['omitted']."""
    return _read(path, "flat", geometry_only)


def loads_glb(data: bytes, *, geometry_only=False):
    """In-memory equivalent of read_glb."""
    return _read(data, "flat", geometry_only, memory=True)


def read_glb_scene(path, *, geometry_only=False):
    """Import local geometry once, with world transforms and material bindings."""
    return _read(path, "scene", geometry_only)


def loads_glb_scene(data: bytes, *, geometry_only=False):
    """In-memory equivalent of read_glb_scene."""
    return _read(data, "scene", geometry_only, memory=True)


def read_glb_auto(path, *, geometry_only=False):
    """Preserve multi-node, GPU-instanced and authored MeshTensor scenes."""
    return _read(path, "auto", geometry_only)


def loads_glb_auto(data: bytes, *, geometry_only=False):
    """In-memory equivalent of read_glb_auto."""
    return _read(data, "auto", geometry_only, memory=True)


def write_glb_scene(path, arrays, metadata, *, gpu_instancing=None):
    """Export shared geometry; gpu_instancing=True batches anonymous root nodes."""
    from ._glb_scene import write_scene
    write_scene(path, arrays, metadata, gpu_instancing=gpu_instancing)


def validate_glb_scene_metadata(arrays, metadata, *, allow_extra_columns=False):
    """Check scene geometry, transforms, hierarchy, materials, bindings and images."""
    from ._glb_scene import validate_scene
    validate_scene(arrays, metadata, allow_extra_columns=allow_extra_columns)


def validate_scene_bindings(arrays, metadata):
    """Check appearance references without touching geometry or image tensors."""
    from ._glb_scene import validate_bindings
    validate_bindings(arrays, metadata)


def _check_authorship(arrays, metadata, omitted, instanced):
    """Do not pass stale authoring instructions on as a verified editable model."""
    if "recipe_mesh_sha256" in metadata:
        from .recipe import extract_recipe
        try:
            _need(not instanced, "Static recipe cannot describe a scene")
            extract_recipe(arrays, metadata)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            for key in ("recipe_mesh_sha256", "recipe", "parts"):
                if key in metadata:
                    omitted.add(key)
                    del metadata[key]
    if "scene_recipe" in metadata or "scene_mesh_sha256" in metadata:
        from .scene import validate_recipe
        try:
            _need(instanced, "A scene recipe is not a static recipe")
            validate_recipe(arrays, metadata)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            for key in ("scene_recipe", "scene_mesh_sha256"):
                if key in metadata:
                    omitted.add(key)
                    del metadata[key]


def _decode(doc, binary, geometry_only, mode):
    asset = _dict(doc.get("asset"), "asset")
    _need(asset.get("version") == "2.0" and asset.get("minVersion", "2.0") == "2.0",
          "Only glTF 2.0 is supported")
    _need(not doc.get("animations") and not doc.get("skins"),
          "Animated or skinned scenes are outside this profile")
    _need(not doc.get("extensions") and not asset.get("extensions"),
          "Top-level or asset extensions unsupported")
    scenes = _list(doc, "scenes")
    scene_id = doc.get("scene", 0)
    scene = _item(scenes, scene_id, "scene")
    _need(not scene.get("extensions"), "Scene extensions unsupported")
    _need(len(scenes) == 1 or geometry_only, "Multiple scenes: select geometry-only explicitly")
    _need(not doc.get("cameras") or geometry_only, "Cameras are outside this profile")
    extras = doc.get("extras", {})
    marker = extras.get(_MARKER) if isinstance(extras, dict) else None
    if isinstance(extras, dict) and _MARKER in extras:
        _dict(marker, "extras.meshtensor_scene")
    if mode == "auto":
        nodes = _list(doc, "nodes")
        multi = sum("mesh" in _dict(n, "node") for n in nodes) > 1
        mode = "scene" if multi or marker is not None or _EXT_GPU in _list(
            doc, "extensionsUsed") else "flat"
    instanced = mode == "scene"
    section = {"source_scene": scene_id}
    section.update({"scene_" + k: v for k, v in _select(scene, "name", "extras").items()})
    section.update({"asset_" + k: v for k, v in _select(asset, "copyright", "extras").items()})
    metadata = {"units": "m", "up_axis": "Y", "glb_scene" if instanced else "glb": section}
    omitted = set()
    if isinstance(extras, dict):
        authored = _dict(extras.get(_RESERVED, {}), "extras.meshtensor")
        _need(not {"glb", "glb_scene", "scene"}.intersection(authored),
              "Reserved keys in extras.meshtensor")
        metadata.update(authored)
        extras = {k: v for k, v in extras.items() if k not in (_RESERVED, _MARKER)}
    if extras != {}:
        section["extras"] = extras
    if not instanced and marker is not None:
        omitted.add("scene mesh references (flattened)")
    if len(scenes) > 1:
        omitted.add("inactive scenes")
    if doc.get("cameras"):
        omitted.add("cameras")
    for field in ("extensionsUsed", "extensionsRequired"):
        names = _list(doc, field)
        _need(all(isinstance(n, str) for n in names) and len(set(names)) == len(names),
              f"Invalid {field}")
        if _EXT_GPU in names:
            _need(instanced, "Use scene import for EXT_mesh_gpu_instancing")
        appearance = [n for n in names if n != _EXT_GPU]
        _need(set(appearance) <= _EXTENSIONS, f"Unsupported GLB extensions: {names}")
        if geometry_only:
            omitted.update(appearance)
        elif appearance:
            section[field] = appearance
    _need(set(_list(doc, "extensionsRequired")) <= set(_list(doc, "extensionsUsed")),
          "Required extension not declared in extensionsUsed")
    if instanced:
        from ._glb_scene import read_scene
        arrays = read_scene(doc, binary, scene, metadata, marker, omitted, geometry_only)
    else:
        section.update(nodes=[], primitives=[])
        arrays = _read_geometry(doc, binary, _instances(doc, scene, omitted),
                                section, omitted, geometry_only)
    if geometry_only:
        omitted.update(key for key in _RESOURCES if doc.get(key))
    else:
        for k in ("materials", "textures", "samplers"):
            if _list(doc, k):
                section[k] = doc[k]
        size = 0
        for i, image in enumerate(_list(doc, "images")):
            _dict(image, "image")
            _need("uri" not in image and not image.get("extensions"), "External images unsupported")
            view, offset, length = _view(doc, binary, image.get("bufferView"))
            _need("byteStride" not in view, "Strided image not supported")
            size += length
            _need(size <= _IMAGE_BYTES, "Embedded image budget exceeded")
            key = f"image_{i}"
            arrays[key] = np.frombuffer(binary, dtype="u1", offset=offset, count=length).copy()
            section.setdefault("images", []).append(
                dict(_select(image, "name", "mimeType", "extras"), array=key))
    _check_authorship(arrays, metadata, omitted, instanced)
    section["omitted"] = sorted(omitted)
    if instanced:
        from ._glb_scene import simplify_plain
        validate_glb_scene_metadata(arrays, metadata)
        simplify_plain(arrays, metadata, marker)
    else:
        validate_glb_metadata(arrays, metadata)
    return arrays, metadata


def _default_section(arrays):
    span = dict(node=0, vertex_start=0, face_start=0, vertex_count=len(arrays["positions"]),
                face_count=len(arrays["indices"]))
    return {"nodes": [{}], "primitives": [span]}


def _validate_channels(arrays):
    for key in ("positions", "indices"):
        _need(key in arrays, f"Missing {key}")
    total = 0
    for key in _SHAPES:
        if key not in arrays:
            continue
        a = arrays[key]
        widths = (3,) if key == "indices" else _SHAPES[key]
        _need(isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[1] in widths
              and len(a) > 0, f"Invalid {key} shape")
        total += a.nbytes
        _need(total <= _GEOMETRY_BYTES, "Expanded geometry exceeds 512 MiB")
        if key == "indices":
            _need(a.dtype.kind == "u" and a.dtype.itemsize == 4, "Expected uint32 indices")
            continue
        _need(a.dtype.kind == "f" and a.dtype.itemsize == 4, f"Expected float32 {key}")
        _need(len(a) == len(arrays["positions"]), f"Inconsistent {key} length")
        _need(np.isfinite(a).all(), f"Non-finite {key}")
        if key == "colors":
            _need(a.min() >= 0 and a.max() <= 1, "Colors must be in [0, 1]")
        elif key in ("normals", "tangents"):
            for i in range(0, len(a), 65536):
                with np.errstate(over="ignore"):
                    norm = np.linalg.norm(a[i:i+65536, :3], axis=1)
                _need(np.all(np.abs(norm - 1) <= 0.0005), f"Expected unit {key}")
    if "tangents" in arrays:
        _need("normals" in arrays and np.all(np.abs(arrays["tangents"][:, 3]) == 1),
              "TANGENT requires NORMAL and handedness ±1")


def _validate_resources(section, arrays, allow_extra_columns, extra_fields=()):
    expected = set(_SHAPES).union(extra_fields)
    images, samplers, textures = (_list(section, key) for key in ("images", "samplers", "textures"))
    size = 0
    for i, item in enumerate(images):
        _dict(item, "image")
        key = f"image_{i}"
        _need(item.get("array") == key and key in arrays, f"Expected {key} tensor")
        _keys(item, ("array", "mimeType", "name", "extras"), "image")
        a = arrays[key]
        _need(isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype == np.dtype("u1"),
              "Image must be a uint8 vector")
        mime = item.get("mimeType")
        _need(isinstance(mime, str) and mime in _SIGNATURES
              and a[:8].tobytes().startswith(_SIGNATURES[mime]),
              "Expected embedded JPEG or PNG")
        size += a.size
        _need(size <= _IMAGE_BYTES, "Embedded image budget exceeded")
        expected.add(key)
    if not allow_extra_columns:
        _need(not set(arrays) - expected,
              f"Unsupported GLB tensor columns: {sorted(set(arrays) - expected, key=str)}")
    for item in samplers:
        _need("extensions" not in _dict(item, "sampler"), "Extended samplers unsupported")
    for item in textures:
        _dict(item, "texture")
        _need("extensions" not in item, "Extended textures unsupported")
        _item(images, item.get("source"), "texture source")
        if "sampler" in item:
            _item(samplers, item["sampler"], "texture sampler")
    ext = _list(section, "extensionsUsed")
    req = _list(section, "extensionsRequired")
    _need(all(isinstance(n, str) for n in ext + req)
          and len(set(ext)) == len(ext) and len(set(req)) == len(req)
          and set(req) <= set(ext) <= _EXTENSIONS, "Unsupported or duplicate GLB extensions")
    for m in _list(section, "materials"):
        _dict(m, "material")
        extra = _dict(m.get("extensions", {}), "material extensions")
        _need(set(extra) <= {"KHR_materials_clearcoat", "KHR_materials_unlit"}
              and set(extra) <= set(ext), "Unsupported or undeclared material extensions")
        pbr = _dict(m.get("pbrMetallicRoughness", {}), "pbrMetallicRoughness")
        coat = _dict(extra.get("KHR_materials_clearcoat", {}), "clearcoat")
        _need(not pbr.get("extensions") and not coat.get("extensions"),
              "Nested PBR and clearcoat extensions unsupported")
        if "KHR_materials_unlit" in extra:
            _dict(extra["KHR_materials_unlit"], "unlit")
        for fields in (m, pbr, coat):
            for key, value in fields.items():
                if not key.endswith("Texture"):
                    continue
                _dict(value, "textureInfo")
                _item(textures, value.get("index"), "texture index")
                ex = _dict(value.get("extensions", {}), "textureInfo extensions")
                _need(set(ex) <= {"KHR_texture_transform"} and set(ex) <= set(ext),
                      "Unsupported or undeclared textureInfo extensions")
                transform = _dict(ex.get("KHR_texture_transform", {}), "texture transform")
                _need("uv" in arrays and _int(value.get("texCoord", 0), "texCoord") == 0
                      and _int(transform.get("texCoord", 0), "texCoord") == 0,
                      "Texture requires TEXCOORD_0, no other UV set supported")


def validate_glb_metadata(arrays, metadata=None, *, allow_extra_columns=False):
    """Validate interchange channels, drawable spans and cross-resource indices.

    This checks the supported bridge invariants, not every glTF JSON property.
    """
    _validate_channels(arrays)
    md = {} if metadata is None else _dict(metadata, "metadata")
    _need(not {"scene", "glb_scene", "scene_recipe", "scene_mesh_sha256"}.intersection(md),
          "Use write_glb_scene for scene metadata")
    _need(md.get("units", "m") == "m" and md.get("up_axis", "Y") == "Y",
          "GLB export requires Y-up coordinates in metres")
    _json_bytes(md)
    section = _dict(md.get("glb", _default_section(arrays)), "glb")
    _keys(section, (*_COMMON_KEYS, "nodes", "primitives"), "glb")
    _check_extras(section)
    _validate_resources(section, arrays, allow_extra_columns)
    nodes = _list(section, "nodes")
    for info in nodes:
        _keys(_dict(info, "node"), ("name", "extras", "mesh_name", "mesh_extras"), "node")
    spans = _list(section, "primitives")
    materials = _list(section, "materials")
    _need(nodes and 0 < len(spans) <= _MAX_PRIMITIVES, "No/too many GLB primitives")
    nv = nf = 0
    node = -1
    for span in spans:
        _dict(span, "primitive")
        _keys(span, ("node", "material", "extras", "vertex_start", "vertex_count",
                     "face_start", "face_count"), "primitive")
        ni = _int(span.get("node"), "primitive node")
        _item(nodes, ni, "primitive node")
        _need(ni == node or ni == node + 1, "Primitives must be in contiguous node order")
        node = ni
        if "material" in span:
            _item(materials, span["material"], "material")
        _need(_int(span.get("vertex_start"), "vertex_start") == nv
              and _int(span.get("face_start"), "face_start") == nf,
              "GLB spans must partition vertex and face arrays without gaps")
        vend = nv + _int(span.get("vertex_count"), "vertex_count", 1)
        fend = nf + _int(span.get("face_count"), "face_count", 1)
        _need(vend <= len(arrays["positions"]) and fend <= len(arrays["indices"]),
              "GLB span out of bounds")
        ix = arrays["indices"][nf:fend]
        _need(int(ix.min()) >= nv and int(ix.max()) < vend,
              "GLB primitive index crosses vertex span")
        nv, nf = vend, fend
    _need(node + 1 == len(nodes) and nv == len(arrays["positions"])
          and nf == len(arrays["indices"]), "GLB spans do not cover all data")


def _check_extras(section):
    extras = section.get("extras")
    _need(not isinstance(extras, dict) or not {_RESERVED, _MARKER}.intersection(extras),
          "Cannot overwrite reserved MeshTensor extras")


class _Buffer:
    def __init__(self):
        self.views = []
        self.accessors = []
        self.data = bytearray()

    def append(self, a, target=None):
        padding = -len(self.data) % 4
        _need(len(self.data) + padding + a.nbytes <= _FILE_BYTES, "GLB exceeds 512 MiB")
        self.data.extend(bytes(padding))
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": a.nbytes}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        self.data.extend(memoryview(np.ascontiguousarray(a)).cast("B"))
        return len(self.views) - 1

    def accessor(self, a, name):
        if name == "indices":
            small = a.max() < 65535  # 0xffff is reserved in a U16 accessor
            a = a.astype("<u2" if small else "<u4", copy=False).reshape(-1)
            target, kind, component = 34963, "SCALAR", 5123 if small else 5125
        else:
            a = a.astype("<f4", copy=False)
            target, kind, component = 34962, "VEC" + str(a.shape[1]), 5126
        spec = dict(bufferView=self.append(a, target), componentType=component,
                    count=len(a), type=kind)
        if name == "positions":
            spec.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        self.accessors.append(spec)
        return len(self.accessors) - 1


def _document(md, section):
    asset = {"version": "2.0", "generator": "MeshTensor"}
    scene = {"nodes": []}
    for prefix, dst, names in (("scene_", scene, ("name", "extras")),
                               ("asset_", asset, ("copyright", "extras"))):
        dst.update({name: section[prefix + name] for name in names if prefix + name in section})
    buf = _Buffer()
    doc = dict(asset=asset, scene=0, scenes=[scene], nodes=[], meshes=[],
               bufferViews=buf.views, accessors=buf.accessors)
    doc.update(_select(section, "extras"))
    for field in ("materials", "textures", "samplers", "extensionsUsed", "extensionsRequired"):
        if section.get(field):
            doc[field] = section[field]
    authored = {k: v for k, v in md.items()
                if k not in ("glb", "glb_scene", "scene", "units", "up_axis")}
    if authored:
        extras = _dict(doc.get("extras", {}), "root extras with semantic annotations")
        doc["extras"] = {**extras, _RESERVED: authored}
    return doc, buf


def _emit_primitive(buf, arrays, v, f, span):
    vs, fs = slice(v, v + span["vertex_count"]), slice(f, f + span["face_count"])
    attrs = {key: buf.accessor(arrays[name][vs], name)
             for key, name in _ATTR.items() if name in arrays}
    local = arrays["indices"][fs] - np.uint32(v)
    return dict(_select(span, "material", "extras"), attributes=attrs,
                indices=buf.accessor(local, "indices"), mode=4)


def write_glb(path, arrays, metadata=None):
    """Write deterministic GLB 2.0, atomically replacing path only after validation."""
    md = {} if metadata is None else metadata
    validate_glb_metadata(arrays, md)
    section = md.get("glb", _default_section(arrays))
    doc, buf = _document(md, section)
    doc["scenes"][0]["nodes"] = list(range(len(section["nodes"])))
    for i, info in enumerate(section["nodes"]):
        doc["nodes"].append(dict(_select(info, "name", "extras"), mesh=i))
        mesh = {"primitives": []}
        for key in ("name", "extras"):
            if "mesh_" + key in info:
                mesh[key] = info["mesh_" + key]
        doc["meshes"].append(mesh)
    for span in section["primitives"]:
        v, f = span["vertex_start"], span["face_start"]
        primitive = _emit_primitive(buf, arrays, v, f, span)
        doc["meshes"][span["node"]]["primitives"].append(primitive)
    _finish(path, doc, buf, section, arrays)


def _finish(path, doc, buf, section, arrays):
    for img in section.get("images", []):
        view = buf.append(arrays[img["array"]])
        doc.setdefault("images", []).append(
            dict(_select(img, "mimeType", "name", "extras"), bufferView=view))
    data = buf.data
    doc["buffers"] = [{"byteLength": len(data)}]
    data.extend(bytes(-len(data) % 4))
    raw = _json_bytes(doc)
    raw += b" " * (-len(raw) % 4)
    total = 28 + len(raw) + len(data)
    _need(total <= _FILE_BYTES, "GLB exceeds 512 MiB")
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(raw), b"JSON"))
            tmp.write(raw)
            tmp.write(struct.pack("<I4s", len(data), b"BIN\0"))
            tmp.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
