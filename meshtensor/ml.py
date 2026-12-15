"""NumPy interfaces to static meshes and instanced scenes. Torch is optional."""

from __future__ import annotations

import json
import math
import operator
from dataclasses import dataclass

import numpy as np

__all__ = ["inspect_summary", "load_mesh", "pack_batch", "PositionTransform",
           "normalize_positions", "reframe", "sample_surface", "part_targets",
           "to_torch", "load_scene", "flatten_scene", "instance_targets"]

_GEOMETRY = ("positions", "indices")
_BLOCK = 65_536
_SUMMARY_BYTES = 4_096
_SCENE_BYTES = 256 << 20
_EXPAND_BLOCK = 16_384
_F32_MAX = float(np.finfo("f4").max)
_INSTANCE_FIELDS = ("instance_mesh_ids", "instance_transforms")
_BINDINGS = "instance_binding_ids"
_SCENE_RESERVED = {*_INSTANCE_FIELDS, _BINDINGS, "mesh_ids", "flattened",
                   "vertex_ptr", "face_ptr"}


def inspect_summary(path) -> dict:
    """Return a bounded, JSON-ready manifest summary, without decoding tensors.

    Text and part names are *declarations*, not inferred semantic ground truth.
    Not a substitute for validating the payload. For the full manifest use
    codec.inspect(). Size bound applies to compact, UTF-8 JSON.
    """
    from . import codec

    manifest = codec.inspect(path)
    raw = manifest["metadata"]
    arrays = manifest["arrays"]
    summary = manifest["summary"]
    out = {k: summary[k] for k in ("vertices", "triangles", "bounds")}
    meta = {}
    fields = {}
    clipped = False

    def clip(s, n):
        nonlocal clipped
        if len(s) > n:
            clipped = True
            return s[:n - 1] + "…"
        return s

    # Whitelist fields: neither full recipes nor arbitrary metadata blobs are
    # useful as a tiny description. Never emit truncated tensor identifiers.
    for key, n in (("name", 96), ("units", 16), ("up_axis", 8),
                   ("handedness", 16), ("description", 192)):
        if isinstance(raw.get(key), str):
            meta[key] = clip(raw[key], n)
    labels = raw.get("labels")
    if isinstance(labels, list):
        meta["labels"] = [clip(v, 48) for v in labels[:8] if isinstance(v, str)]
        clipped |= len(meta["labels"]) != len(labels)
    parts = raw.get("parts")
    if isinstance(parts, list):
        meta["part_count"] = len(parts)
        meta["part_ids"] = [
            clip(p["id"], 48) for p in parts[:8]
            if isinstance(p, dict) and isinstance(p.get("id"), str)
        ]
        clipped |= len(meta["part_ids"]) != len(parts)
    if isinstance(raw.get("recipe"), dict) or isinstance(raw.get("scene_recipe"), dict):
        meta["has_recipe"] = True
    scene = codec.is_scene(raw)
    if scene:
        meshes = raw["scene"]["meshes"]
        out.update(bounds_space="mesh_local", unique_meshes=len(meshes),
                   instances=arrays["instance_mesh_ids"]["shape"][0])
        meta["mesh_ids"] = [clip(m["id"], 48) for m in meshes[:8]]
        clipped |= len(meshes) > 8
    glb_key = "glb_scene" if scene else "glb"
    glb = raw.get(glb_key)
    if isinstance(glb, dict):
        stats = {}
        for k in ("primitives", "materials", "textures", "images", "samplers", "bindings"):
            v = glb.get(k)
            if isinstance(v, list):
                stats[k] = len(v)
            elif type(v) is int and 0 <= v <= 2**63 - 1:
                stats[k] = v
        if isinstance(glb.get("omitted"), list):
            omitted = glb["omitted"]
            stats["omitted"] = [clip(v, 48) for v in omitted[:6] if isinstance(v, str)]
            clipped |= len(stats["omitted"]) != len(omitted)
        if stats:
            meta[glb_key] = stats
    preferred = _GEOMETRY + (_INSTANCE_FIELDS + (_BINDINGS,) if scene else ())
    preferred += ("normals", "uv", "colors", "tangents")
    for k in (*preferred, *sorted(arrays.keys() - set(preferred))):
        if k not in arrays:
            continue
        if len(fields) >= 16 or len(k) > 64:
            clipped = True
            continue
        fields[k] = {field: arrays[k][field] for field in ("shape", "dtype")}
    out.update(arrays=fields, array_count=len(arrays), metadata=meta, truncated=clipped)

    # Count actual encoded bytes, including JSON-escaped control characters.
    def oversized():
        return len(json.dumps(out, ensure_ascii=False, separators=(",", ":"))
                   .encode("utf-8")) > _SUMMARY_BYTES

    for key in ("description", "labels", glb_key, "part_ids", "mesh_ids", "name"):
        if not oversized():
            return out
        meta.pop(key, None)
        out["truncated"] = True
    while len(fields) > 2 and oversized():
        fields.popitem()
        out["truncated"] = True
    return out


def _names(attributes):
    if isinstance(attributes, str):
        attributes = (attributes,)
    fields = tuple(attributes)
    if not all(isinstance(k, str) and k for k in fields):
        raise ValueError("attributes must be nonempty names")
    if len(set(fields)) != len(fields) or set(fields).intersection(_GEOMETRY):
        raise ValueError("request each extra attribute once; geometry is implicit")
    return fields


def load_mesh(path, *, attributes=(), mmap=True, verify=True) -> dict:
    """Load geometry and only the extra named fields (e.g. attributes=['uv'])."""
    from . import codec

    arrays, _ = codec.read(path, fields=_GEOMETRY + _names(attributes),
                           mmap=mmap, verify=verify, scene=False)
    return arrays


def _finite_rows(a):
    return all(np.isfinite(a[i:i + _BLOCK]).all() for i in range(0, len(a), _BLOCK))


def _array(value):
    if np.ma.isMaskedArray(value):
        raise ValueError("masked array: pass values and mask as separate columns")
    return np.asarray(value)


def _points(positions):
    p = _array(positions)
    if p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind != "f" or p.dtype.itemsize != 4:
        raise ValueError("positions must be float32 [N, 3]")
    if not _finite_rows(p):
        raise ValueError("positions must be finite")
    return p


def _geometry(mesh):
    if mesh.get("flattened") is False or (
            mesh.get("flattened") is not True and all(name in mesh for name in _INSTANCE_FIELDS)):
        raise ValueError("expected world geometry; load the scene with flatten=True first")
    p = _points(mesh["positions"])
    f = _array(mesh["indices"])
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu":
        raise ValueError("indices must be an integer array [M, 3]")
    if f.size and (int(f.min()) < 0 or int(f.max()) >= len(p)):
        raise ValueError("triangle index out of bounds")
    return p, f


def pack_batch(meshes, *, attributes=()) -> dict:
    """Stack meshes without padding. Prefix offsets delimit each input graph.

    Requested extra fields must be vertex-aligned, with identical dtypes and
    trailing dimensions. No masks, implicit imputation, or input mutation.
    """
    attrs = _names(attributes)
    if {"vertex_ptr", "face_ptr"}.intersection(attrs):
        raise ValueError("vertex_ptr and face_ptr are reserved batch keys")
    rows = []
    for mesh in meshes:
        p, f = _geometry(mesh)
        extras = {}
        for name in attrs:
            a = _array(mesh[name])
            if a.ndim < 1 or a.shape[0] != len(p) or a.dtype.kind not in "biuf":
                raise ValueError(f"expected a numeric vertex attribute: {name}")
            if rows:
                ref = rows[0][2][name]
                if a.shape[1:] != ref.shape[1:] or a.dtype != ref.dtype:
                    raise ValueError(f"inconsistent shape or dtype: {name}")
            extras[name] = a
        rows.append((p, f, extras))
    if not rows:
        raise ValueError("cannot batch zero meshes")
    vp = np.cumsum([0] + [len(row[0]) for row in rows], dtype=np.int64)
    fp = np.cumsum([0] + [len(row[1]) for row in rows], dtype=np.int64)
    faces = np.empty((fp[-1], 3), dtype=np.int64)
    for i, (_, f, _) in enumerate(rows):
        # Verify indices *before* adding the offset; negative indices into a
        # previous graph must never become valid by concatenation.
        np.add(f, vp[i], dtype=np.int64, out=faces[fp[i]:fp[i + 1]])
    batch = {
        "positions": np.concatenate([row[0] for row in rows]),
        "indices": faces,
        "vertex_ptr": vp,
        "face_ptr": fp,
    }
    for name in attrs:
        batch[name] = np.concatenate([row[2][name] for row in rows])
    return batch


@dataclass(frozen=True)
class PositionTransform:
    """Inverse of unit-box normalization, in the supplied coordinate system."""

    center: tuple[float, float, float]
    scale: float

    def restore(self, normalized) -> np.ndarray:
        """Decode into float64; normalization's float32 rounding still applies."""
        p = np.array(_array(normalized), dtype=np.float64, copy=True, order="C")
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("expected [N, 3] normalized coordinates")
        p *= self.scale
        p += self.center
        return p


def normalize_positions(positions) -> tuple[np.ndarray, PositionTransform]:
    """Center the AABB and scale its longest extent to 2, preserving aspect."""
    p = _points(positions)
    if not len(p):
        raise ValueError("normalization needs at least one vertex")
    lo = p.min(axis=0).astype(np.float64)
    hi = p.max(axis=0).astype(np.float64)
    center = (lo + hi) * 0.5
    scale = float((hi - lo).max() * 0.5) or 1.0
    # Use double intermediates without materializing a whole float64 mesh.
    norm = np.empty(p.shape, dtype=np.float32)
    work = np.empty((min(len(p), _BLOCK), 3), dtype=np.float64)
    for start in range(0, len(p), _BLOCK):
        view = p[start:start + _BLOCK]
        chunk = work[:len(view)]
        np.subtract(view, center, out=chunk)
        np.divide(chunk, scale, out=norm[start:start + _BLOCK])
    return norm, PositionTransform(tuple(map(float, center)), scale)


def reframe(mesh, *, axes=(1, 2, 3), scale=1.0) -> dict:
    """Apply a signed 1-based axis permutation and positive uniform unit scale.

    Normals and tangent directions follow the same orthogonal map. Reflections
    reverse each triangle and flip the fourth component of glTF tangents.
    Nonstandard attributes are not transformed; pass only frame-invariant extras.
    """
    try:
        axes = tuple(axes)
        if any(isinstance(a, (bool, np.bool_)) for a in axes):
            raise ValueError("boolean axes are not valid")
        axes = tuple(operator.index(a) for a in axes)
    except TypeError as exc:
        raise ValueError("axes must be signed integer indices") from exc
    if sorted(map(abs, axes)) != [1, 2, 3]:
        raise ValueError("axes must be a signed permutation of (1, 2, 3)")
    if isinstance(scale, (bool, np.bool_)):
        raise ValueError("boolean scale is not valid")
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    p, f = _geometry(mesh)
    order = tuple(abs(i) - 1 for i in axes)
    signs = tuple(1 if i > 0 else -1 for i in axes)

    # Column-wise output keeps temporary memory bounded for mapped inputs.
    def map_xyz(src, factor=1.0):
        dst = np.empty(src.shape, dtype=src.dtype)
        for j, k in enumerate(order):
            np.multiply(src[:, k], signs[j] * factor, dtype=np.float64, out=dst[:, j])
        return dst

    with np.errstate(over="ignore", invalid="ignore"):
        remapped = map_xyz(p, scale)
    if not _finite_rows(remapped):
        raise ValueError("rescaled positions exceed float32 range")
    result = dict(mesh, positions=remapped)
    if "normals" in mesh:
        n = _array(mesh["normals"])
        if n.shape != p.shape or n.dtype.kind != "f" or not _finite_rows(n):
            raise ValueError("normals must match positions and be finite")
        result["normals"] = map_xyz(n)
    inversions = sum(order[i] > order[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    reflected = (int(inversions) + sum(k < 0 for k in axes)) % 2
    if reflected:
        flipped = f.copy(order="C")
        flipped[:, 1], flipped[:, 2] = f[:, 2], f[:, 1]
        result["indices"] = flipped
    if "tangents" in mesh:
        t = _array(mesh["tangents"])
        if (t.shape != (len(p), 4) or t.dtype.kind != "f"
                or not _finite_rows(t) or not all(
                    np.all(np.abs(t[i:i + _BLOCK, 3]) == 1)
                    for i in range(0, len(t), _BLOCK))):
            raise ValueError("expected finite [N, 4] tangents with handedness ±1")
        dst = map_xyz(t)
        np.multiply(t[:, 3], -1 if reflected else 1, out=dst[:, 3])
        result["tangents"] = dst
    if mesh.get("flattened") is True:
        # Source-to-world transforms remain useful provenance after reframing.
        from . import codec
        old = _array(mesh["instance_transforms"])
        expected = codec.transform_signs(old) * (-1 if reflected else 1)
        new = np.empty_like(old)
        with np.errstate(over="ignore", invalid="ignore"):
            for j, k in enumerate(order):
                np.multiply(old[:, k], signs[j] * scale, dtype=np.float64, out=new[:, j])
        if not _finite_rows(new):
            raise ValueError("rescaled transforms exceed float32 range")
        if not np.array_equal(codec.transform_signs(new), expected):
            raise ValueError("rescaling changed the expected orientation in float32")
        result["instance_transforms"] = new
    return result


def sample_surface(mesh, count, *, seed=0, return_info=False):
    """Sample triangles proportionally to area and points uniformly within them.

    With return_info=True, return (float32 points, int64 face ids, float64
    barycentric weights) so the caller can transfer continuous features or
    look up discrete triangle labels, with no automatic averaging of IDs.
    """
    if isinstance(count, (bool, np.bool_)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("count and seed must be nonnegative integers")
    count, seed = operator.index(count), operator.index(seed)
    if count < 0 or seed < 0:
        raise ValueError("count and seed must be nonnegative integers")
    p, f = _geometry(mesh)
    if count == 0:
        points = np.empty((0, 3), dtype=np.float32)
        if return_info:
            return points, np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float64)
        return points
    cumulative = np.empty(len(f), dtype=np.float64)
    for start in range(0, len(f), _BLOCK):
        # Compute twice-area in double precision even for large float32 meshes.
        tri = p[f[start:start + _BLOCK]].astype(np.float64)
        a = tri[:, 1] - tri[:, 0]
        b = tri[:, 2] - tri[:, 0]
        cumulative[start:start + len(tri)] = np.linalg.norm(np.cross(a, b), axis=1)
    np.cumsum(cumulative, out=cumulative)
    total = cumulative[-1] if cumulative.size else 0.0
    if total <= 0 or not np.isfinite(total):
        raise ValueError("surface area must be positive and finite")
    rng = np.random.Generator(np.random.PCG64(seed))
    points = np.empty((count, 3), dtype=np.float32)
    if return_info:
        face_ids = np.empty(count, dtype=np.int64)
        weights = np.empty((count, 3), dtype=np.float64)
    for start in range(0, count, _BLOCK):
        end = min(start + _BLOCK, count)
        t, u, v = rng.random((end - start, 3)).T
        target = np.minimum(t * total, np.nextafter(total, 0.0))
        ids = np.searchsorted(cumulative, target, side="right")
        r = np.sqrt(u)
        w = np.column_stack((1.0 - r, r * (1.0 - v), r * v))
        points[start:end] = np.einsum("ij,ijk->ik", w, p[f[ids]])
        if return_info:
            face_ids[start:end] = ids
            weights[start:end] = w
    if return_info:
        return points, face_ids, weights
    return points


def part_targets(metadata, face_ids, *, triangle_count):
    """Return local int64 part labels for face IDs and their ordered string IDs.

    Requires an explicit, complete, contiguous face partition. Labels are local
    to the file; reconcile them across assets using a dataset vocabulary.
    """
    if isinstance(triangle_count, (bool, np.bool_)):
        raise ValueError("triangle_count must be a positive integer")
    n = operator.index(triangle_count)
    if not 0 < n <= np.iinfo(np.int64).max:
        raise ValueError("triangle_count must be a positive int64")
    faces = _array(face_ids)
    if faces.ndim != 1 or faces.dtype.kind not in "ui":
        raise ValueError("face_ids must be a 1D integer array")
    if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= n):
        raise ValueError("face id out of bounds")
    parts = metadata.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("explicit parts metadata required")
    end = 0
    ends, names, seen = [], [], set()
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("part must be an object")
        name, start, size = part.get("id"), part.get("face_start"), part.get("face_count")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("each part needs a unique nonempty string id")
        if type(start) is not int or start != end or type(size) is not int or size <= 0:
            raise ValueError("expected ordered, contiguous, nonempty part ranges")
        end += size
        ends.append(end)
        seen.add(name)
        names.append(name)
    if end != n:
        raise ValueError("part ranges must cover every triangle exactly once")
    ids = np.searchsorted(np.asarray(ends, dtype=np.int64),
                          faces.astype(np.int64, copy=False), side="right")
    return ids.astype(np.int64, copy=False), tuple(names)


def _torch_array(key, array, copy):
    """torch.from_numpy cannot safely write read-only or reversed arrays."""
    a = _array(array)
    if key in ("indices", "instance_mesh_ids", _BINDINGS):
        if a.dtype.kind not in "iu" or (a.size and (
            int(a.min()) < 0 or int(a.max()) > np.iinfo(np.int64).max
        )):
            raise ValueError(f"{key} must fit nonnegative signed int64")
        dtype = np.dtype(np.int64)
    else:
        dtype = a.dtype.newbyteorder("=")
    if a.dtype.kind not in "biuf":
        raise ValueError(f"expected a real numeric tensor: {key}")
    # A length-1 dimension can still have an arbitrary byte stride in a
    # C-contiguous, aligned array. Torch requires integral element strides.
    if (copy or not (a.flags.writeable and a.flags.c_contiguous and a.flags.aligned)
            or a.dtype != dtype or any(s < 0 or s % a.itemsize for s in a.strides)):
        a = np.array(a, dtype=dtype, order="C", copy=True)
    return a


def to_torch(batch, *, copy=False):
    """Convert to CPU tensors, copying read-only mmap data and using long indices."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("to_torch requires an optional PyTorch installation") from exc
    tensors = {}
    for key, value in batch.items():
        if ((key == "mesh_ids" and isinstance(value, tuple)
             and all(isinstance(v, str) for v in value))
                or (key == "flattened" and type(value) is bool)):
            tensors[key] = value
        else:
            tensors[key] = torch.from_numpy(_torch_array(key, value, copy))
    return tensors


def _scene_options(attributes, max_bytes):
    attrs = _names(attributes)
    if _SCENE_RESERVED.intersection(attrs):
        raise ValueError("scene descriptors and offsets are not vertex attributes")
    if type(max_bytes) is not int or not 0 < max_bytes <= np.iinfo(np.intp).max:
        raise ValueError("max_bytes must be a positive addressable integer")
    return attrs


def _scene_fields(names, attrs, scene):
    fields = _GEOMETRY + attrs
    if scene:
        fields += _INSTANCE_FIELDS
        if _BINDINGS in names:
            fields += (_BINDINGS,)
    return fields


def load_scene(path, *, flatten=False, attributes=(), mmap=True, verify=True,
               max_bytes=_SCENE_BYTES, backend="numpy") -> dict:
    """Load unique local meshes plus transforms, or expand into a world batch.

    By default vertex_ptr and face_ptr delimit unique meshes, not instances.
    With flatten=True they delimit instances in file order. instance_mesh_ids
    indexes the tuple mesh_ids in both modes. A static input acts as one mesh
    with one identity instance. max_bytes caps selected input and numeric
    output separately; it does not specify total process or scratch memory.
    """
    from . import codec

    if type(flatten) is not bool or backend not in ("numpy", "torch"):
        raise ValueError("flatten must be bool and backend 'numpy' or 'torch'")
    attrs = _scene_options(attributes, max_bytes)
    manifest = codec.inspect(path)
    scene = codec.is_scene(manifest["metadata"])
    fields = _scene_fields(manifest["arrays"], attrs, scene)
    # read rechecks the physical profile and byte budget on its own file
    # handle. All array addressing below uses only data from that call.
    arrays, meta = codec.read(path, fields=fields, mmap=mmap, verify=verify,
                              max_bytes=max_bytes, scene=scene)
    if scene and not verify:
        # Never index through unchecked mesh IDs, even on the trusted CRC path.
        codec.validate_scene(arrays, meta)
    return _scene_batch(arrays, meta, scene, attrs, flatten, max_bytes, backend)


def flatten_scene(arrays, metadata, *, attributes=(), max_bytes=_SCENE_BYTES) -> dict:
    """Validate a decoded scene and expand the selected columns to world space."""
    from . import codec

    attrs = _scene_options(attributes, max_bytes)
    fields = _scene_fields(arrays, attrs, True)
    if not all(name in arrays for name in fields):
        raise ValueError("missing required or requested scene column")
    selected = {name: arrays[name] for name in fields}
    if not all(isinstance(a, np.ndarray) for a in selected.values()):
        raise ValueError("expected NumPy arrays for decoded scene columns")
    if sum(a.nbytes for a in selected.values()) > max_bytes:
        raise ValueError("selected scene columns exceed max_bytes")
    codec.validate_scene(selected, metadata)
    return _scene_batch(selected, metadata, True, attrs, True, max_bytes, "numpy")


def _row_bytes(arrays, attrs):
    size = 12  # float32 XYZ
    n = len(arrays["positions"])
    for name in attrs:
        a = arrays[name]
        if len(a) != n or not a.size:
            raise ValueError(f"expected a nonempty per-vertex column: {name}")
        if name == "tangents":
            if (a.shape != (n, 4) or a.dtype.kind != "f" or a.dtype.itemsize != 4
                    or not all(np.all(np.abs(a[i:i + _BLOCK, 3]) == 1)
                               for i in range(0, n, _BLOCK))):
                raise ValueError("expected float32[N,4] tangents with handedness ±1")
        size += a.nbytes // n
    return size


def _scene_batch(arrays, meta, scene, attrs, flatten, limit, backend):
    """Calculate the full output size in Python integers before expanding."""
    n, f = len(arrays["positions"]), len(arrays["indices"])
    row_bytes = _row_bytes(arrays, attrs)
    if scene:
        meshes = meta["scene"]["meshes"]
        names = tuple(mesh["id"] for mesh in meshes)
        src_v = np.array([m["vertex_start"] for m in meshes] + [n], dtype=np.int64)
        src_f = np.array([m["face_start"] for m in meshes] + [f], dtype=np.int64)
        ids, transforms = (arrays[k] for k in _INSTANCE_FIELDS)
        if "glb_scene" in meta or _BINDINGS in arrays:
            from .glb import validate_scene_bindings
            validate_scene_bindings(arrays, meta)
    else:
        label = meta.get("name")
        names = (label if isinstance(label, str) and label.strip() else "mesh_0",)
        src_v = np.array([0, n], dtype=np.int64)
        src_f = np.array([0, f], dtype=np.int64)
        ids = np.zeros(1, dtype=np.uint32)
        transforms = np.eye(3, 4, dtype=np.float32)[None, :, :]

    k = len(ids)
    if scene and flatten:
        # Count uses, not expanded rows: K repeated large meshes need only
        # a small histogram until the output budget has been checked.
        uses = np.zeros(len(names), dtype=np.int64)
        for start in range(0, k, _BLOCK):
            block = ids[start:start + _BLOCK]
            uses += np.bincount(block.astype(np.intp, copy=False), minlength=len(names))
        n = sum(int(c) * int(u) for c, u in zip(np.diff(src_v), uses))
        f = sum(int(c) * int(u) for c, u in zip(np.diff(src_f), uses))

    torch = backend == "torch"
    needed = n * row_bytes + f * (24 if flatten or torch else 12)
    needed += 16 * ((k if flatten else len(names)) + 1)  # two int64 pointers
    needed += transforms.nbytes + k * (8 if torch else 4) * (1 + (_BINDINGS in arrays))
    if needed > limit:
        raise ValueError(f"scene output requires {needed} bytes, max_bytes={limit}")

    out = {"mesh_ids": names, "flattened": flatten, "instance_mesh_ids": ids,
           "instance_transforms": transforms}
    if _BINDINGS in arrays:
        out[_BINDINGS] = arrays[_BINDINGS]
    if scene and flatten:
        _expand(out, arrays, attrs, src_v, src_f, n, f, row_bytes)
    else:
        out.update(vertex_ptr=src_v, face_ptr=src_f)
        out.update((name, arrays[name]) for name in _GEOMETRY + attrs)
        if flatten:
            out["indices"] = out["indices"].astype(np.int64, copy=False)
    return to_torch(out) if torch else out


def _expanded_ptr(src_ptr, ids):
    ptr = np.empty(len(ids) + 1, dtype=np.int64)
    ptr[0] = 0
    counts = np.diff(src_ptr)
    for start in range(0, len(ids), _BLOCK):
        ptr[start + 1:start + 1 + _BLOCK] = counts[ids[start:start + _BLOCK]]
    np.cumsum(ptr, out=ptr)
    return ptr


def _rows(ptr, source_ptr, ids, block_size):
    """Map a bounded span of output rows to instances and unique input rows."""
    for start in range(0, int(ptr[-1]), block_size):
        stop = min(start + block_size, int(ptr[-1]))
        row = np.arange(start, stop, dtype=np.int64)
        ix = np.searchsorted(ptr[1:], row, side="right")
        row -= ptr[ix]
        row += source_ptr[ids[ix]]
        yield slice(start, stop), ix, row


def _unit(v):
    # Scale first to avoid overflowing a norm. A stored zero direction
    # means no usable direction and is kept as zero, never divided by zero.
    if not np.isfinite(v).all():
        raise ValueError("non-finite transformed direction")
    largest = np.max(np.abs(v), axis=1, keepdims=True)
    np.divide(v, largest, out=v, where=largest != 0)
    lengths = np.linalg.norm(v, axis=1, keepdims=True)
    np.divide(v, lengths, out=v, where=lengths != 0)
    return v


def _expand_contiguous(out, arrays, src_v, src_f, signs):
    """Fast geometry-only path: one matrix per instance, no per-row gather."""
    source = np.asarray(arrays["positions"])
    faces = np.asarray(arrays["indices"])
    transforms = np.asarray(out["instance_transforms"])
    vp, fp = out["vertex_ptr"], out["face_ptr"]
    ids = np.asarray(out["instance_mesh_ids"])
    i = 0
    while i < len(ids):
        m = ids[i]
        v0, v1 = map(int, src_v[m:m + 2])
        f0, f1 = map(int, src_f[m:m + 2])
        nv, nf = v1 - v0, f1 - f0
        # Batch adjacent references to the same mesh only if all their
        # output fits a block. Split a single oversized mesh into blocks.
        stop = min(len(ids), i + min(_EXPAND_BLOCK // nv, _BLOCK // nf))
        j = i + 1
        while j < stop and ids[j] == m:
            j += 1
        t = transforms[i:j].astype(np.float64)
        dst = out["positions"][vp[i]:vp[j]].reshape(j - i, nv, 3)
        for a in range(0, nv, _EXPAND_BLOCK):
            b = min(a + _EXPAND_BLOCK, nv)
            world = source[v0 + a:v0 + b] @ t[:, :, :3].transpose(0, 2, 1)
            world += t[:, None, :, 3]
            if not np.max(np.abs(world)) <= _F32_MAX:
                raise ValueError("world positions exceed float32 range")
            dst[:, a:b] = world
        # Global source indices may need negative as well as positive shifts.
        offset = (vp[i:j] - v0)[:, None, None]
        flipped = signs[i:j] < 0
        dst = out["indices"][fp[i]:fp[j]].reshape(j - i, nf, 3)
        for a in range(0, nf, _BLOCK):
            b = min(a + _BLOCK, nf)
            block = dst[:, a:b]
            np.add(faces[f0 + a:f0 + b], offset, dtype=np.int64, out=block)
            if flipped.any():
                block[flipped, :, 1], block[flipped, :, 2] = (
                    block[flipped, :, 2], block[flipped, :, 1])
        i = j


def _expand(out, arrays, attrs, src_v, src_f, n, f, row_bytes):
    from . import codec

    ids, transforms = (out[k] for k in _INSTANCE_FIELDS)
    signs = codec.transform_signs(transforms)
    vp = out["vertex_ptr"] = _expanded_ptr(src_v, ids)
    fp = out["face_ptr"] = _expanded_ptr(src_f, ids)
    positions = out["positions"] = np.empty((n, 3), dtype=np.float32)
    indices = out["indices"] = np.empty((f, 3), dtype=np.int64)
    if not attrs and (len(ids) <= 16 or n >= 64 * len(ids)):
        _expand_contiguous(out, arrays, src_v, src_f, signs)
        return
    for name in attrs:
        a = arrays[name]
        out[name] = np.empty((n,) + a.shape[1:], dtype=a.dtype)

    # Never build the common K x vertices x 3 x 4 broadcast. Even for
    # one million tiny instances matrix work is vectorized in small blocks.
    block_size = min(_EXPAND_BLOCK, max(1, (1 << 20) // row_bytes))
    plain = [name for name in attrs if name not in ("normals", "tangents")]
    for dest, ix, src in _rows(vp, src_v, ids, block_size):
        first = int(ix[0])
        basis = transforms[first:int(ix[-1]) + 1, :, :3].astype(np.float64)
        local = ix - first
        matrix = basis[local]
        world = np.einsum("nij,nj->ni", matrix, arrays["positions"][src])
        world += transforms[ix, :, 3]
        if not np.max(np.abs(world)) <= _F32_MAX:
            raise ValueError("world positions exceed float32 range")
        positions[dest] = world
        if "normals" in attrs:
            # cofactor(A) = det(A) A^-T. Its sign-corrected result has the
            # inverse-transpose direction without dividing by a tiny determinant.
            cof = np.cross(basis[:, (1, 2, 0)], basis[:, (2, 0, 1)])
            normal = np.einsum("nij,nj->ni", cof[local], arrays["normals"][src])
            out["normals"][dest] = _unit(normal) * signs[ix, None]
        if "tangents" in attrs:
            tangent = arrays["tangents"][src]
            direction = np.einsum("nij,nj->ni", matrix, tangent[:, :3])
            out["tangents"][dest, :3] = _unit(direction)
            out["tangents"][dest, 3] = tangent[:, 3] * signs[ix]
        for name in plain:
            if len(src) == 1:  # one wide feature row need not be copied twice
                out[name][dest.start] = arrays[name][src[0]]
            else:
                out[name][dest] = arrays[name][src]

    for dest, ix, src in _rows(fp, src_f, ids, _BLOCK):
        faces = indices[dest]
        offset = vp[ix] - src_v[ids[ix]]
        np.add(arrays["indices"][src], offset[:, None], dtype=np.int64, out=faces)
        reflected = signs[ix] < 0
        faces[reflected, 1], faces[reflected, 2] = faces[reflected, 2], faces[reflected, 1]


def instance_targets(batch, face_ids):
    """Resolve world triangle IDs to instance rows and local mesh ordinals."""
    if batch.get("flattened") is not True:
        raise ValueError("instance targets require a flattened scene")
    faces = _array(face_ids)
    ptr = _array(batch["face_ptr"])
    ids = _array(batch["instance_mesh_ids"])
    if (ptr.ndim != 1 or ptr.dtype.kind not in "iu" or ids.ndim != 1
            or ids.dtype.kind not in "iu" or not len(ids) or len(ptr) != len(ids) + 1
            or ptr[0] != 0 or ptr[-1] != len(batch["indices"])
            or np.any(ptr[1:] < ptr[:-1]) or int(ids.min()) < 0
            or int(ids.max()) >= len(batch["mesh_ids"])):
        raise ValueError("invalid instance mapping")
    if (faces.ndim != 1 or faces.dtype.kind not in "iu" or
            (faces.size and (int(faces.min()) < 0 or int(faces.max()) >= int(ptr[-1])))):
        raise ValueError("expected valid 1D integer face IDs")
    ix = np.searchsorted(ptr[1:], faces.astype(np.int64, copy=False), side="right")
    return ix.astype(np.int64, copy=False), ids[ix].astype(np.int64, copy=False)
