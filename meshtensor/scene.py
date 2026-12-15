"""Human-editable scene recipes; one mesh table and no per-instance JSON in MTEN.

The declarative authoring profile is intentionally narrower than the binary
scene format. Instance references are ID strings here, ordered table offsets
on disk. A local-to-world matrix acts on homogeneous column vectors.
"""
from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import codec, recipe

SCHEMA = "mten.scene-recipe/1"
MAX_SOURCE_BYTES = 32 << 20
MAX_ASSET_BYTES = 768 << 10
MAX_SOURCE_INSTANCES = 100_000
MAX_SOURCE_MESHES = 256
MAX_VERTICES = 1_000_000
MAX_FACES = 2_000_000
_INSTANCE_FIELDS = ("instance_mesh_ids", "instance_transforms")
_STATIC = ("schema", "name", "labels", "description", "meshes")
_POSE = ("pos", "rot", "scale", "matrix")


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def street(count=12):
    """Generate one reusable bin and two rows of placements facing the street."""
    if type(count) is not int or not 1 <= count <= MAX_SOURCE_INSTANCES:
        raise ValueError(f"count must be in 1..{MAX_SOURCE_INSTANCES}")
    asset = json.loads(files("meshtensor").joinpath("trash_bin.json").read_text("utf-8"))
    rows = (count + 1) // 2
    instances = []
    for i in range(count):
        side = -1 if i % 2 == 0 else 1
        instances.append({"mesh_id": "trash_bin",
                          "pos": [side * 1.7, 0, ((rows-1)/2 - i//2) * 2],
                          "rot": [0, -90*side, 0]})
    return {"schema": SCHEMA, "name": "Bin street", "labels": ["street", "instancing"],
            "meshes": {"trash_bin": asset}, "instances": instances}


def read_scene(path=None):
    """Load a scene source or generate the bundled example."""
    if path is None:
        return street()
    value = read_source(path)
    if value.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    return value


def read_source(path):
    """Read either bounded recipe schema. The compiler validates its contents."""
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError("scene recipe exceeds 32 MiB")
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=recipe._pairs)
    except RecursionError as exc:
        raise ValueError("source too deeply nested") from exc
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    if value.get("schema") != SCHEMA and len(data) > recipe.MAX_RECIPE_BYTES:
        raise ValueError("recipe exceeds 128 KiB")
    return value


def _library(source):
    recipe._unique_keys(source, _STATIC)
    if source.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA}")
    meshes = source.get("meshes")
    if not isinstance(meshes, dict) or not 1 <= len(meshes) <= MAX_SOURCE_MESHES:
        raise ValueError("expected a mesh dictionary containing 1..256 assets")
    if not all(isinstance(k, str) and recipe._ID.fullmatch(k) for k in meshes):
        raise ValueError("mesh identifiers must be short ASCII names")
    labels = source.get("labels", [])
    if not isinstance(labels, list) or len(labels) > 64:
        raise ValueError("expected at most 64 labels")
    metadata = {"name": recipe._text(source.get("name"), 128),
                "labels": [recipe._text(v, 64) for v in labels],
                "units": "m", "up_axis": "Y"}
    if "description" in source:
        metadata["description"] = recipe._text(source["description"], 1024)
    try:
        encoded = _json(source)
    except RecursionError as exc:
        raise ValueError("mesh library too deeply nested") from exc
    if len(encoded.encode("utf-8")) > MAX_ASSET_BYTES:
        raise ValueError("mesh library exceeds 768 KiB")
    entries = []
    columns = {k: [] for k in recipe._CORE}
    vo = fo = 0
    for key in sorted(meshes):
        values, _ = recipe.compile_recipe(meshes[key])
        nv, nf = len(values["positions"]), len(values["indices"])
        if vo+nv > MAX_VERTICES or fo+nf > MAX_FACES:
            raise ValueError("scene source has too many unique vertices or triangles")
        entries.append({"id": key, "vertex_start": vo, "vertex_count": nv,
                        "face_start": fo, "face_count": nf})
        for field, array in values.items():
            columns[field].append(array + np.uint32(vo) if field == "indices" else array)
        vo += nv
        fo += nf
    arrays = {k: np.concatenate(v).astype(v[0].dtype, copy=False) for k, v in columns.items()}
    metadata["scene"] = {"schema": "mten.scene/1", "meshes": entries}
    metadata["scene_recipe"] = json.loads(encoded)
    metadata["scene_mesh_sha256"] = recipe._digest(arrays)
    return arrays, metadata


def _matrix(item):
    if "matrix" in item:
        m = item["matrix"]
        if any(k in item for k in ("pos", "rot", "scale")):
            raise ValueError("matrix and pos/rot/scale are mutually exclusive")
        if not isinstance(m, list) or len(m) != 3 or any(
                not isinstance(row, list) or len(row) != 4 or
                not all(type(x) in (int, float) and -1e6 <= x <= 1e6 for x in row)
                for row in m):
            raise ValueError("expected a finite 3x4 matrix (components of magnitude <= 1e6)")
        return np.asarray(m, dtype="<f4")
    t = recipe._vec("pos", item.get("pos", [0, 0, 0]))
    r = recipe._vec("rot", item.get("rot", [0, 0, 0]))
    s = recipe._vec("scale", item.get("scale", [1, 1, 1]))
    if np.any(np.abs(s) < 1e-8):
        raise ValueError("scale magnitude must be at least 1e-8")
    rot = recipe._rotate(r)
    # Exact right angles avoid epsilon skew in common repeated grid layouts.
    rot[np.abs(rot) < 1e-14] = 0
    return np.column_stack((rot * s, t)).astype("<f4")


def compile_scene(source):
    """Compile ordered instances, storing each named mesh only once."""
    recipe._unique_keys(source, (*_STATIC, "instances"))
    instances = source.get("instances")
    if not isinstance(instances, list) or not 1 <= len(instances) <= MAX_SOURCE_INSTANCES:
        raise ValueError(f"expected 1..{MAX_SOURCE_INSTANCES} instances")
    arrays, metadata = _library({k: v for k, v in source.items() if k != "instances"})
    names = {m["id"]: i for i, m in enumerate(metadata["scene"]["meshes"])}
    refs = np.empty(len(instances), dtype="<u4")
    transforms = np.empty((len(instances), 3, 4), dtype="<f4")
    for i, instance in enumerate(instances):
        recipe._unique_keys(instance, ("mesh_id", *_POSE))
        key = instance.get("mesh_id")
        if not isinstance(key, str) or key not in names:
            raise ValueError(f"instance {i} refers to unknown mesh_id")
        refs[i] = names[key]
        transforms[i] = _matrix(instance)
    arrays["instance_mesh_ids"] = refs
    arrays["instance_transforms"] = transforms
    codec.validate_scene(arrays, metadata)
    return arrays, metadata


def _verified_library(arrays, metadata, *, plain=False):
    """Verify source against stored prototype geometry, not billions of copies."""
    codec.validate_scene(arrays, metadata)
    if "scene_recipe" not in metadata or "scene_mesh_sha256" not in metadata:
        raise ValueError("no embedded scene source; an arbitrary GLB is not a recipe")
    if not all(k in arrays for k in recipe._CORE) or (
            recipe._digest(arrays) != metadata["scene_mesh_sha256"]):
        raise ValueError("stale scene source: prototype arrays changed")
    rebuilt, derived = _library(metadata["scene_recipe"])
    if derived["scene"] != metadata["scene"] or not np.array_equal(
            rebuilt["indices"], arrays["indices"]):
        raise ValueError("scene recipe does not match the mesh table or topology")
    for k in ("positions", "normals", "colors"):
        if arrays[k].shape != rebuilt[k].shape or not np.allclose(
                arrays[k], rebuilt[k], rtol=1e-6, atol=1e-8):
            raise ValueError(f"scene recipe does not match {k}")
    if plain and (set(arrays) != set((*recipe._CORE, *_INSTANCE_FIELDS)) or
                  set(derived) != set(metadata) or any(derived[k] != metadata[k]
                  for k in derived if k != "scene_mesh_sha256")):
        raise ValueError("asset edit requires a standalone recipe scene; export the source first")
    return derived["scene_recipe"]


def validate_recipe(arrays, metadata):
    """Recompile the unique mesh declarations and check them against the data."""
    _verified_library(arrays, metadata)


def _swap_library(arrays, metadata, updated, changed_id):
    # Preserve the exact placement bits, including reflections.
    changed, meta = _library(updated)
    # An unaffected prototype might have been compiled on another CPU. Keep
    # those precise bits even if trig libraries differ in the last ULP. Face
    # indices were checked above; the rebuilt indices include any new offsets.
    for old, new in zip(metadata["scene"]["meshes"], meta["scene"]["meshes"], strict=True):
        if old["id"] == changed_id:
            continue
        src, dst, size = old["vertex_start"], new["vertex_start"], old["vertex_count"]
        for key in ("positions", "colors", "normals"):
            changed[key][dst:dst+size] = arrays[key][src:src+size]
    meta["scene_mesh_sha256"] = recipe._digest(changed)
    for key in _INSTANCE_FIELDS:
        changed[key] = np.array(arrays[key], copy=True)
    codec.validate_scene(changed, meta)
    return changed, meta


def edit_asset(arrays, metadata, mesh_id, part_id, patch):
    """Edit one named part once; all its placements see the same change."""
    current = _verified_library(arrays, metadata, plain=True)
    if mesh_id not in current["meshes"]:
        raise ValueError("unknown mesh ID")
    proto = current["meshes"][mesh_id]
    _, recipe_meta = recipe.edit_part(*recipe.compile_recipe(proto), part_id, patch)
    current["meshes"][mesh_id] = recipe_meta["recipe"]
    return _swap_library(arrays, metadata, current, mesh_id)


def replace_asset(arrays, metadata, mesh_id, source):
    """Change a whole prototype, keeping all mesh IDs and placements stable."""
    current = _verified_library(arrays, metadata, plain=True)
    if mesh_id not in current["meshes"]:
        raise ValueError("unknown mesh ID")
    current["meshes"][mesh_id] = source
    return _swap_library(arrays, metadata, current, mesh_id)


def extract_asset(arrays, metadata, mesh_id):
    source = _verified_library(arrays, metadata)
    if mesh_id not in source["meshes"]:
        raise ValueError("unknown mesh ID")
    return source["meshes"][mesh_id]


def _decimal(row):
    """Use short decimal spellings that round-trip to the same f32 words."""
    return [float(str(value)) for value in row]


def _decompose(matrix):
    linear = matrix[:, :3].astype(np.float64)
    scales = np.linalg.norm(linear, axis=0)
    if np.any(scales < 1e-8) or np.any(scales > 1e6 + 0.1):
        return None
    if np.linalg.det(linear) < 0:
        scales[0] *= -1
    rot = linear / scales
    if not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=2e-6):
        return None
    cy = np.hypot(rot[0, 0], rot[1, 0])
    y = np.arctan2(-rot[2, 0], cy)
    if cy > 1e-8:
        x, z = np.arctan2(rot[2, 1], rot[2, 2]), np.arctan2(rot[1, 0], rot[0, 0])
    else:
        x, z = np.arctan2(-rot[1, 2], rot[1, 1]), 0.
    return np.rad2deg([x, y, z]), scales


def placement(matrix):
    """Recover concise exact TRS where possible; never round away affine data."""
    matrix = np.asarray(matrix, dtype="<f4")
    if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected finite 3x4 affine matrix")
    decomposition = _decompose(matrix)
    if decomposition is not None and np.max(np.abs(matrix)) <= 1e6:
        rotation, scales = decomposition
        for digits in (5, 7, 10, 15):
            rounded = scales.round(digits)
            if np.min(np.abs(rounded)) < 1e-8 or np.max(np.abs(rounded)) > 1e6:
                continue
            angles = rotation.round(digits)
            angles[angles == 0] = 0.
            candidate = {"pos": _decimal(matrix[:, 3]), "rot": angles.tolist()}
            if not np.array_equal(rounded, np.ones(3)):
                candidate["scale"] = rounded.tolist()
            if _matrix(candidate).tobytes() == matrix.tobytes():
                return candidate
    return {"matrix": [_decimal(row) for row in matrix]}


def records(arrays, metadata, *, offset=0, limit=16):
    """Return a small page of resolved instance references without geometry."""
    if not codec.is_scene(metadata) or not isinstance(metadata["scene"].get("meshes"), list):
        raise ValueError("expected a scene")
    if type(limit) is not int or not 1 <= limit <= 256:
        raise ValueError("limit must be in 1..256")
    refs, transforms = (arrays[name] for name in _INSTANCE_FIELDS)
    if type(offset) is not int or not 0 <= offset <= len(refs):
        raise ValueError("offset outside the instance table")
    meshes = metadata["scene"]["meshes"]
    stop = min(offset + limit, len(refs))
    if refs.shape != (len(refs),) or refs.dtype.kind != "u" or transforms.shape != (len(refs), 3, 4):
        raise ValueError("invalid placement table")
    if np.any(refs[offset:stop] >= len(meshes)):
        raise ValueError("unknown mesh reference")
    rows = [{"index": i, "mesh_id": meshes[int(refs[i])]["id"], **placement(transforms[i])}
            for i in range(offset, stop)]
    return {"instances": rows, "total": len(refs), "next": stop if stop < len(refs) else None}


def extract_scene(arrays, metadata):
    """A lossless *geometry* source; spelling and Euler decomposition may differ."""
    source = _verified_library(arrays, metadata)
    refs, transforms = (arrays[name] for name in _INSTANCE_FIELDS)
    if len(refs) > MAX_SOURCE_INSTANCES or np.max(np.abs(transforms)) > 1e6:
        raise ValueError("scene exceeds the JSON authoring profile; extract a single mesh instead")
    names = [m["id"] for m in metadata["scene"]["meshes"]]
    rows = [{"mesh_id": names[int(idx)], **placement(mat)}
            for idx, mat in zip(refs, transforms, strict=True)]
    source["instances"] = rows
    if len(_json(source).encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("source exceeds 32 MiB; extract a single mesh instead")
    return source


def edit_instance(arrays, metadata, index, patch):
    """Change one placement or mesh reference without touching any geometry."""
    _verified_library(arrays, metadata, plain=True)
    refs, transforms = (arrays[name] for name in _INSTANCE_FIELDS)
    if type(index) is not int or not 0 <= index < len(refs):
        raise ValueError("instance index outside table")
    recipe._unique_keys(patch, ("mesh_id", *_POSE))
    if not patch:
        raise ValueError("empty instance edit")
    changed = dict(arrays)
    if "mesh_id" in patch:
        names = [m["id"] for m in metadata["scene"]["meshes"]]
        if not isinstance(patch["mesh_id"], str) or patch["mesh_id"] not in names:
            raise ValueError("unknown mesh ID")
        changed["instance_mesh_ids"] = refs.copy()
        changed["instance_mesh_ids"][index] = names.index(patch["mesh_id"])
    pose = {k: patch[k] for k in _POSE if k in patch}
    if pose:
        changed["instance_transforms"] = transforms.copy()
        old = transforms[index]
        if "matrix" in pose:
            updated = _matrix(pose)
        elif set(pose) == {"pos"}:
            updated = old.copy()
            updated[:, 3] = recipe._vec("pos", pose["pos"])
        else:
            original = placement(old)
            if "matrix" in original:
                raise ValueError("rotation/scale not exactly decomposable; set a full 3x4 matrix")
            updated = _matrix({**original, **pose})
        changed["instance_transforms"][index] = updated
    codec.validate_scene(changed, metadata)
    return changed, metadata

