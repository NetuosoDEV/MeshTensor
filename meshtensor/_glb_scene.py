"""GLB scene profile. The public entry points live in meshtensor.glb.

Geometry is keyed on ordered accessors, not on a node, a material, or a nearly
equal vertex. Alternative materials share the geometry via appearance bindings.
"""
from __future__ import annotations

import numpy as np

from . import codec, glb as g
from .glb import GLBError, _dict, _int, _item, _keys, _list, _need, _select

_INSTANCE_FIELDS = ("instance_mesh_ids", "instance_transforms", "instance_binding_ids")
_BLOCK = 16384


def _key(mesh, omitted, geometry_only):
    """Identity by complete primitive accessor tuples; no fuzzy deduplication."""
    parts = _list(mesh, "primitives")
    _need(parts and "weights" not in mesh and not mesh.get("extensions"),
          "Empty mesh, morph targets or unsupported mesh extensions")
    result = []
    for p in parts:
        attrs = g._primitive(p, omitted, geometry_only)
        channels = tuple((k, _int(attrs[k], "attribute accessor")) for k in g._ATTR
                         if k in attrs)
        indices = _int(p["indices"], "indices") if "indices" in p else None
        result.append((channels, indices))
    return tuple(result)


def _mesh_id(name, index, taken):
    if (not isinstance(name, str) or not name.strip() or name in taken
            or len(name.encode("utf-8")) > 256 or any(ord(c) < 32 for c in name)):
        name, suffix = f"mesh_{index}", 0
        while name in taken:
            suffix += 1
            name = f"mesh_{index}_{suffix}"
    taken.add(name)
    return name


def _catalog(doc, nodes, marker, omitted, geometry_only):
    """Separate unique geometry from material-specific glTF mesh records."""
    meshes = _list(doc, "meshes")
    used = {n["mesh"] for _, n, mesh, _, _ in nodes if mesh is not None}
    _need(used, "No mesh instances in active scene")
    if marker is not None:
        _keys(marker, ("ids", "map", "schema", "plain"), "scene marker")
        ids, mapping = _list(marker, "ids"), _list(marker, "map")
        _need(marker.get("schema") == codec.SCENE_SCHEMA and 0 < len(ids) <= codec.MAX_MESHES
              and len(mapping) == len(meshes) and type(marker.get("plain", False)) is bool,
              "Invalid MeshTensor scene marker")
        # MTEN libraries may include authored prototypes with no active placements.
        sources = range(len(meshes))
        if len(used) != len(meshes) and len(nodes) == len(_list(doc, "nodes")):
            omitted.discard("unused nodes or meshes")
        unique = [None] * len(ids)
    else:
        sources = sorted(used)
        ids, unique = [], []
    lookup, bindings, references, taken = {}, [], {}, set()
    count = 0
    for source in sources:
        mesh = _item(meshes, source, "mesh")
        key = _key(mesh, omitted, geometry_only)
        count += len(key)
        _need(count <= g._MAX_PRIMITIVES, "Too many GLB primitive bindings")
        if marker is not None:
            mid = _int(mapping[source], "marker mesh")
            _need(mid < len(ids), "Mesh marker out of bounds")
            if unique[mid] is None:
                unique[mid] = mesh
            else:
                _need(lookup.get(key) == mid, "Contradictory MeshTensor scene marker")
            _need(key not in lookup or lookup[key] == mid, "Ambiguous MeshTensor mesh ID")
            lookup[key] = mid
        else:
            if key not in lookup:
                _need(len(unique) < codec.MAX_MESHES, "Too many unique meshes")
                lookup[key] = len(unique)
                ids.append(_mesh_id(mesh.get("name"), len(unique), taken))
                unique.append(mesh)
            mid = lookup[key]
        references[source] = (mid, len(bindings))
        fields = ("extras",) if geometry_only else ("material", "extras")
        bindings.append(dict(_select(mesh, "name", "extras"), mesh=mid,
                             primitives=[_select(p, *fields) for p in mesh["primitives"]]))
    _need(all(mesh is not None for mesh in unique), "Incomplete MeshTensor mesh table")
    return ids, unique, bindings, references


def _geometry(doc, binary, unique, ids, omitted, geometry_only):
    # Reuse all static accessor validation, normalization and byte accounting.
    identity = np.eye(4)
    occurrences = (({}, mesh, identity) for mesh in unique)
    info = {"nodes": [], "primitives": []}
    arrays = g._read_geometry(doc, binary, occurrences, info, omitted, geometry_only)
    layouts = [[] for _ in ids]
    for span in info["primitives"]:
        layouts[span["node"]].append(_select(span, "vertex_count", "face_count"))
    meshes = []
    v = f = 0
    for key, spans in zip(ids, layouts):
        nv = sum(p["vertex_count"] for p in spans)
        nf = sum(p["face_count"] for p in spans)
        meshes.append(dict(id=key, vertex_start=v, vertex_count=nv, face_start=f, face_count=nf))
        v, f = v + nv, f + nf
    return arrays, layouts, {"schema": codec.SCENE_SCHEMA, "meshes": meshes}


def _gpu_streams(doc, binary, node):
    ext = _dict(node["extensions"][g._EXT_GPU], g._EXT_GPU)
    _keys(ext, ("attributes",), g._EXT_GPU)
    attrs = _dict(ext.get("attributes"), "GPU instance attributes")
    _need(attrs and set(attrs) <= set(g._INSTANCE_ATTRS),
          "GPU instancing requires only TRANSLATION, ROTATION or SCALE; custom data unsupported")
    values = {k: g._access(doc, binary, acc, k) for k, acc in attrs.items()}
    _need(len({len(a) for a in values.values()}) == 1, "Inconsistent GPU instance counts")
    return values, len(next(iter(values.values())))


def _rotations(src):
    q = src.astype(np.float64)
    tol = 1e-4
    if src.dtype.kind == "i":
        denom = np.iinfo(src.dtype).max
        q = np.maximum(q / denom, -1.0)
        tol = 2 / denom
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    _need(np.all(np.abs(norm - 1) <= tol), "Expected normalized GPU rotation")
    x, y, z, w = (q / norm).T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)


def _gpu_transforms(dst, values, world):
    """EXT_mesh_gpu_instancing: parent · local · T · R · S. No extra base copy."""
    for start in range(0, len(dst), _BLOCK):
        sl = slice(start, start + _BLOCK)
        basis = _rotations(values["ROTATION"][sl]) if "ROTATION" in values else np.eye(3)
        if "SCALE" in values:
            basis = basis * values["SCALE"][sl, None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            dst[sl, :, :3] = world[:3, :3] @ basis
            dst[sl, :, 3] = world[:3, 3]
            if "TRANSLATION" in values:
                translated = values["TRANSLATION"][sl] @ world[:3, :3].T
                dst[sl, :, 3] = translated + world[:3, 3]


def read_scene(doc, binary, scene, metadata, marker, omitted, geometry_only):
    nodes = list(g._walk(doc, scene, omitted, gpu=True))
    ids, unique, bindings, refs = _catalog(doc, nodes, marker, omitted, geometry_only)
    arrays, layouts, metadata["scene"] = _geometry(doc, binary, unique, ids, omitted, geometry_only)
    section = metadata["glb_scene"]
    section.update(layouts=layouts, bindings=bindings)
    planned = []
    total = 0
    for _, node, mesh, _, _ in nodes:
        if node.get("extensions"):
            values, count = _gpu_streams(doc, binary, node)
        else:
            values, count = None, int(mesh is not None)
        planned.append((values, count))
        total += count
        _need(total <= codec.MAX_INSTANCES, "Too many GLB instances")
    _need(sum(a.nbytes for a in arrays.values()) + total * 56 <= g._GEOMETRY_BYTES,
          "Scene geometry and instance columns exceed 512 MiB")
    mids = arrays["instance_mesh_ids"] = np.empty(total, "<u4")
    bids = arrays["instance_binding_ids"] = np.empty(total, "<u4")
    poses = arrays["instance_transforms"] = np.empty((total, 3, 4), "<f4")
    hierarchy, names = [], {}
    nested = False
    row = 0
    for (parent, node, mesh, local, world), (values, count) in zip(nodes, planned):
        part = {"parent": parent}
        info = _select(node, "name", "extras")
        nested |= parent >= 0 or mesh is None or values is not None
        if mesh is None or values is not None:
            part.update(info)
            part["matrix"] = local.T.ravel().tolist()
        if mesh is not None:
            sl = slice(row, row + count)
            mids[sl], bids[sl] = refs[node["mesh"]]
            if values is None:
                if info:
                    names[str(row)] = info
                part["instance"] = row
                with np.errstate(over="ignore"):
                    poses[row] = world[:3]
            else:
                part.update(first=row, count=count)
                _gpu_transforms(poses[sl], values, world)
            row += count
        hierarchy.append(part)
    if names:
        section["nodes"] = names
    if nested:
        section["hierarchy"] = hierarchy
    return arrays


def simplify_plain(arrays, metadata, marker):
    """Round-trip a clean authored library without adding synthetic GLB baggage."""
    if marker is None or not marker.get("plain"):
        return
    section = metadata["glb_scene"]
    if (set(section) - {"source_scene", "omitted", "layouts", "bindings", "hierarchy"}
            or section["omitted"] or section["source_scene"] != 0):
        return
    layouts, bindings = section["layouts"], section["bindings"]
    if (any(len(spans) != 1 for spans in layouts) or len(bindings) != len(layouts) or
            any(b != {"mesh": i, "primitives": [{}]} for i, b in enumerate(bindings))):
        return
    for node in section.get("hierarchy", []):
        if (set(node) != {"parent", "first", "count", "matrix"}
                or node["parent"] != -1 or node["matrix"] != np.eye(4).ravel().tolist()):
            return
    del arrays["instance_binding_ids"]
    del metadata["glb_scene"]


def validate_bindings(arrays, metadata):
    section = _dict(metadata.get("glb_scene", {}), "glb_scene")
    bindings = _list(section, "bindings")
    refs = arrays.get("instance_binding_ids")
    if "bindings" not in section and "instance_binding_ids" not in arrays:
        return
    mids = arrays.get("instance_mesh_ids")
    _need(isinstance(refs, np.ndarray) and isinstance(mids, np.ndarray)
          and refs.ndim == 1 and refs.shape == mids.shape and len(refs) > 0
          and refs.dtype == np.dtype("<u4") and mids.dtype == np.dtype("<u4"),
          "instance_binding_ids must match uint32 instance_mesh_ids")
    _need(int(refs.max()) < len(bindings), "Instance binding index out of range")
    owner_ids = [_int(_dict(b, "binding").get("mesh"), "binding mesh") for b in bindings]
    table = _list(_dict(metadata.get("scene"), "scene"), "meshes")
    _need(max(owner_ids) < len(table), "Binding mesh out of range")
    owners = np.asarray(owner_ids, dtype="<u4")
    _need(np.array_equal(owners[refs], mids), "Instance binding belongs to a different mesh")


def _layouts(section, meshes):
    if "layouts" in section:
        return _list(section, "layouts")
    return [[_select(mesh, "vertex_count", "face_count")] for mesh in meshes]


def _bindings(section, layouts):
    if "bindings" in section:
        return _list(section, "bindings")
    return [{"mesh": i, "primitives": [{} for _ in spans]} for i, spans in enumerate(layouts)]


def _validate_layouts(arrays, meshes, layouts):
    _need(len(layouts) == len(meshes), "Expected one layout per unique mesh")
    count = 0
    for mesh, spans in zip(meshes, layouts):
        _need(isinstance(spans, list) and spans, "Expected a non-empty primitive layout")
        count += len(spans)
        _need(count <= g._MAX_PRIMITIVES, "Too many unique primitives")
        v, f = mesh["vertex_start"], mesh["face_start"]
        end_v, end_f = v + mesh["vertex_count"], f + mesh["face_count"]
        for span in spans:
            _keys(_dict(span, "layout"), ("vertex_count", "face_count"), "layout")
            nv = _int(span.get("vertex_count"), "vertex_count", 1)
            nf = _int(span.get("face_count"), "face_count", 1)
            _need(v + nv <= end_v and f + nf <= end_f, "Layout span exceeds mesh")
            ix = arrays["indices"][f:f + nf]
            _need(int(ix.min()) >= v and int(ix.max()) < v + nv,
                  "Primitive index crosses its vertex span")
            v += nv
            f += nf
        _need((v, f) == (end_v, end_f), "Primitive layout must tile the whole mesh")


def _validate_appearances(section, layouts):
    materials = _list(section, "materials")
    owners = set()
    count = 0
    for b in _bindings(section, layouts):
        _keys(_dict(b, "binding"), ("mesh", "name", "extras", "primitives"), "binding")
        mid = _int(b.get("mesh"), "binding mesh")
        owners.add(mid)
        parts = _list(b, "primitives")
        _need(mid < len(layouts) and len(parts) == len(layouts[mid]),
              "Binding layout does not match mesh")
        count += len(parts)
        _need(count <= g._MAX_PRIMITIVES, "Too many primitive bindings")
        for p in parts:
            _keys(_dict(p, "binding primitive"), ("material", "extras"), "binding primitive")
            if "material" in p:
                _item(materials, p["material"], "material")
    _need(len(owners) == len(layouts), "Some scene meshes have no appearance binding")


def _validate_hierarchy(section, refs):
    nodes = _dict(section.get("nodes", {}), "scene nodes")
    named = set()
    for key, node in nodes.items():
        _need(isinstance(key, str) and len(key) <= 7 and key.isascii() and key.isdigit()
              and str(int(key)) == key and int(key) < len(refs), "Invalid instance name index")
        _keys(_dict(node, "node"), ("name", "extras"), "scene node")
        named.add(int(key))
    if "hierarchy" not in section:
        return
    records = _list(section, "hierarchy")
    _need(0 < len(records) <= g._MAX_NODES, "Invalid hierarchy size")
    path = [-1]
    seen = 0
    for index, node in enumerate(records):
        _dict(node, "hierarchy node")
        parent = node.get("parent")
        _need(type(parent) is int and -1 <= parent < index, "Invalid hierarchy parent")
        while path and path[-1] != parent:
            path.pop()
        _need(path, "Hierarchy is not in depth-first order")
        path.append(index)
        if "instance" in node:
            _keys(node, ("parent", "instance"), "hierarchy mesh")
            _need(_int(node["instance"], "instance") == seen < len(refs),
                  "Hierarchy rows are not contiguous")
            seen += 1
        else:
            _keys(node, ("parent", "matrix", "name", "extras", "first", "count"), "group")
            _need("matrix" in node, "Group lacks a local matrix")
            g._local(node)
            if "count" in node or "first" in node:
                count = _int(node.get("count"), "GPU count", 1)
                _need(_int(node.get("first"), "GPU start") == seen and seen + count <= len(refs),
                      "GPU group does not tile instance rows")
                _need(np.all(refs[seen:seen + count] == refs[seen]),
                      "GPU group must share a single binding")
                _need(not named or not any(i in named for i in range(seen, seen + count)),
                      "GPU instance groups cannot carry per-row node names")
                seen += count
    _need(seen == len(refs), "Hierarchy does not cover all instance rows")


def validate_scene(arrays, metadata, *, allow_extra_columns=False):
    try:
        codec.validate_scene(arrays, metadata)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise GLBError(f"Invalid MeshTensor scene: {exc}") from exc
    _need(not {"glb", "recipe_mesh_sha256"}.intersection(metadata),
          "Cannot attach flat GLB or static recipe metadata to a scene")
    _need(metadata.get("units", "m") == "m" and metadata.get("up_axis", "Y") == "Y",
          "GLB scenes require Y-up coordinates in metres")
    g._validate_channels(arrays)
    section = _dict(metadata.get("glb_scene", {}), "glb_scene")
    _keys(section, (*g._COMMON_KEYS, "bindings", "nodes", "layouts", "hierarchy"), "glb_scene")
    g._check_extras(section)
    g._validate_resources(section, arrays, allow_extra_columns, _INSTANCE_FIELDS)
    total = sum(arrays[k].nbytes for k in (*g._SHAPES, *_INSTANCE_FIELDS) if k in arrays)
    _need(total <= g._GEOMETRY_BYTES, "Scene geometry and instance columns exceed 512 MiB")
    meshes = metadata["scene"]["meshes"]
    layouts = _layouts(section, meshes)
    _validate_layouts(arrays, meshes, layouts)
    validate_bindings(arrays, metadata)
    _validate_appearances(section, layouts)
    _validate_hierarchy(section, arrays.get("instance_binding_ids", arrays["instance_mesh_ids"]))



def _quaternions(r):
    """Stable XYZW conversion near 180 degrees: start with the largest term."""
    x, y, z = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    t = np.column_stack((1+x-y-z, 1-x+y-z, 1-x-y+z, 1+x+y+z))
    k = np.argmax(t, axis=1)
    xy = r[:, 0, 1] + r[:, 1, 0]
    xz = r[:, 0, 2] + r[:, 2, 0]
    yz = r[:, 1, 2] + r[:, 2, 1]
    xw = r[:, 2, 1] - r[:, 1, 2]
    yw = r[:, 0, 2] - r[:, 2, 0]
    zw = r[:, 1, 0] - r[:, 0, 1]
    q = np.empty_like(t)
    for i, cols in enumerate(((t[:, 0], xy, xz, xw), (xy, t[:, 1], yz, yw),
                              (xz, yz, t[:, 2], zw), (xw, yw, zw, t[:, 3]))):
        mask = k == i
        q[mask] = np.column_stack([col[mask] for col in cols])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def _inverse(world):
    try:
        inverse = np.linalg.inv(world)
    except np.linalg.LinAlgError as exc:
        raise GLBError("Cannot recover singular parent transform") from exc
    _need(np.isfinite(inverse).all(), "Non-finite parent inverse")
    return inverse


def _gpu_node(doc, buf, node, transforms, world):
    """Recover instance-local TRS in blocks. Reflections use a signed X scale."""
    inv = _inverse(world)
    count = len(transforms)
    t = np.empty((count, 3), "<f4")
    r = np.empty((count, 4), "<f4")
    s = np.empty((count, 3), "<f4")
    for start in range(0, count, _BLOCK):
        sl = slice(start, start + _BLOCK)
        poses = transforms[sl].astype(np.float64)
        basis = inv[:3, :3] @ poses[:, :, :3]
        rot, scale = g._trs_basis(basis)
        negative = np.linalg.det(rot) < 0
        rot[negative, :, 0] *= -1
        scale[negative, 0] *= -1
        with np.errstate(over="ignore", invalid="ignore"):
            t[sl] = poses[:, :, 3] @ inv[:3, :3].T + inv[:3, 3]
            r[sl] = _quaternions(rot)
            s[sl] = scale
    _need(np.isfinite(t).all() and np.isfinite(s).all() and np.all(s != 0),
          "Cannot represent GPU instance TRS in float32")
    attrs = {"TRANSLATION": buf.accessor(t, "TRANSLATION")}
    if not np.all(r == [0, 0, 0, 1]):
        attrs["ROTATION"] = buf.accessor(r, "ROTATION")
    if not np.all(s == 1):
        attrs["SCALE"] = buf.accessor(s, "SCALE")
    node["extensions"] = {g._EXT_GPU: {"attributes": attrs}}
    for key in ("extensionsUsed", "extensionsRequired"):
        if g._EXT_GPU not in doc.get(key, []):
            doc[key] = [*doc.get(key, []), g._EXT_GPU]


def _batch_plan(refs):
    """Only group consecutive equal appearances: row order is part of MTEN."""
    changes = np.flatnonzero(refs[1:] != refs[:-1]) + 1
    _need(len(changes) < g._MAX_NODES, "Too many GPU runs; group adjacent bindings first")
    first = 0
    for stop in (*changes.tolist(), len(refs)):
        yield {"parent": -1, "matrix": np.eye(4).ravel().tolist(),
               "first": first, "count": stop - first}
        first = stop


def _write_nodes(doc, buf, section, arrays, gpu_instancing):
    poses = arrays["instance_transforms"]
    refs = arrays.get("instance_binding_ids", arrays["instance_mesh_ids"])
    names = section.get("nodes", {})
    identity = np.eye(4)
    if "hierarchy" in section:
        plan = section["hierarchy"]
        has_gpu = any("count" in entry for entry in plan)
        _need(gpu_instancing is not True or has_gpu,
              "Cannot batch an existing hierarchy without changing its grouping")
        if gpu_instancing is False:
            n = len(plan) + sum(entry.get("count", 0) for entry in plan)
            _need(n <= g._MAX_NODES, "Too many GLB nodes to expand GPU groups")
    elif gpu_instancing is True or (gpu_instancing is None and len(refs) > g._MAX_NODES):
        _need(not names, "GPU batching would drop per-node names or extras")
        plan = _batch_plan(refs)
    else:
        _need(len(refs) <= g._MAX_NODES, "Too many GLB nodes; try gpu_instancing=True")
        plan = ({"parent": -1, "instance": i} for i in range(len(refs)))
    worlds, emitted = [], []
    for record in plan:
        parent = record["parent"]
        parent_world = identity if parent == -1 else worlds[parent]
        if "instance" in record:
            row = record["instance"]
            world = identity.copy()
            world[:3] = poses[row]
            local = world if parent == -1 else _inverse(parent_world) @ world
            g._trs_basis(local[:3, :3])
            node = dict(names.get(str(row), {}), mesh=int(refs[row]))
        else:
            node = _select(record, "name", "extras")
            local = g._local(record)
            world = parent_world @ local
            if "count" in record and gpu_instancing is not False:
                start = record["first"]
                node["mesh"] = int(refs[start])
                _gpu_node(doc, buf, node, poses[start:start + record["count"]], world)
        _need(np.isfinite(world).all() and np.isfinite(local).all(),
              "Non-finite hierarchy transform")
        if not np.array_equal(local, identity):
            node["matrix"] = local.T.ravel().tolist()
        if parent == -1:
            doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        else:
            doc["nodes"][emitted[parent]].setdefault("children", []).append(len(doc["nodes"]))
        emitted.append(len(doc["nodes"]))
        doc["nodes"].append(node)
        worlds.append(world)
        if "count" in record and gpu_instancing is False:
            # Keep the extension node as a group; ordinary children still
            # inherit only the group transform, not individual instance TRS.
            inv = _inverse(world)
            for row in range(record["first"], record["first"] + record["count"]):
                pose = identity.copy()
                pose[:3] = poses[row]
                local = inv @ pose
                g._trs_basis(local[:3, :3])
                node.setdefault("children", []).append(len(doc["nodes"]))
                doc["nodes"].append({"mesh": int(refs[row]), "matrix": local.T.ravel().tolist()})


def write_scene(path, arrays, metadata, *, gpu_instancing=None):
    _need(gpu_instancing is None or type(gpu_instancing) is bool,
          "gpu_instancing must be True, False or None")
    validate_scene(arrays, metadata)
    section = metadata.get("glb_scene", {})
    meshes = metadata["scene"]["meshes"]
    layouts = _layouts(section, meshes)
    bindings = _bindings(section, layouts)
    doc, buf = g._document(metadata, section)
    marker = {"schema": codec.SCENE_SCHEMA, "ids": [m["id"] for m in meshes],
              "map": [b["mesh"] for b in bindings], "plain": "glb_scene" not in metadata}
    extras = _dict(doc.get("extras", {}), "root extras with MeshTensor scene marker")
    doc["extras"] = {**extras, g._MARKER: marker}

    # Allocate each attribute/index accessor once; glTF mesh variants only
    # duplicate a small primitive JSON record and the material reference.
    accessors = []
    for mesh, spans in zip(meshes, layouts):
        v, f = mesh["vertex_start"], mesh["face_start"]
        group = []
        for span in spans:
            group.append(g._emit_primitive(buf, arrays, v, f, span))
            v += span["vertex_count"]
            f += span["face_count"]
        accessors.append(group)
    for b in bindings:
        parts = [{**geom, **look} for geom, look in zip(accessors[b["mesh"]], b["primitives"])]
        doc["meshes"].append(dict(_select(b, "name", "extras"), primitives=parts))
    _write_nodes(doc, buf, section, arrays, gpu_instancing)
    g._finish(path, doc, buf, section, arrays)

