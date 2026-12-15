"""An optional, small JSON authoring language for MeshTensor primitives.

No expression language, file references, code execution or GLB reconstruction.
Coordinates are in metres, Y up. Euler angles (X, then Y, then Z) are degrees.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from importlib.resources import files
from pathlib import Path

import numpy as np

SCHEMA = "mten.recipe/1"
MAX_RECIPE_BYTES = 128 * 1024
MAX_VERTICES = 250_000
MAX_FACES = 500_000
MAX_PARTS = 256
_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_CORE = ("positions", "indices", "normals", "colors")


def _pairs(fields):
    result = {}
    for k, value in fields:
        if k in result:
            raise ValueError(f"duplicate JSON key: {k!r}")
        result[k] = value
    return result


def read_recipe(path: str | Path | None = None) -> dict:
    """Read a bounded, plain UTF-8 JSON recipe (or the bundled demo)."""
    target = files("meshtensor").joinpath("relay.json") if path is None else Path(path)
    with target.open("rb") as stream:
        raw = stream.read(MAX_RECIPE_BYTES + 1)
    if len(raw) > MAX_RECIPE_BYTES:
        raise ValueError("recipe exceeds 128 KiB")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    except RecursionError as exc:
        raise ValueError("recipe too deeply nested") from exc
    if not isinstance(value, dict):
        raise ValueError("a recipe must be a JSON object")
    return value


def _vec(key, vector, *, positive=False):
    if not isinstance(vector, list) or len(vector) != 3:
        raise ValueError(f"{key} must be a JSON array of three numbers")
    for x in vector:
        if type(x) not in (float, int) or not (-1e6 <= x <= 1e6) or (positive and x <= 0):
            raise ValueError(f"invalid {key}: require finite {'positive ' if positive else ''}"
                             "components with magnitude <= 1e6")
    return np.asarray(vector, dtype=np.float64)


def _box():
    # A face has four vertices so the normal stays flat at each edge.
    vertices, normals, triangles = [], [], []
    axes = np.eye(3)
    for axis in range(3):
        for sign in (1, -1):
            n = axes[axis] * sign
            u = axes[(axis + 1) % 3]
            v = axes[(axis + 2) % 3] * sign
            first = len(vertices)
            vertices.extend((n-u-v, n+u-v, n+u+v, n-u+v))
            normals.extend([n] * 4)
            triangles.extend(((first, first+1, first+2), (first, first+2, first+3)))
    return np.asarray(vertices), np.asarray(normals), np.asarray(triangles)


def _circle(segments):
    angle = np.arange(segments, dtype=np.float64) * (2.0 * math.pi / segments)
    return np.column_stack((np.cos(angle), np.zeros(segments), np.sin(angle)))


def _cylinder(n):
    ring = _circle(n)
    up = np.array([0., 1., 0.])
    lower, upper = ring - up, ring + up
    # Duplicate cap rings, but not the side seam.
    vertices = np.vstack((lower, upper, lower, upper, -up, up))
    cap = np.broadcast_to(up, ring.shape)
    normals = np.vstack((ring, ring, -cap, cap, -up, up))
    i = np.arange(n)
    j = (i + 1) % n
    center = np.full(n, 4*n)
    faces = np.vstack((np.column_stack((i, i+n, j+n)),
                       np.column_stack((i, j+n, j)),
                       np.column_stack((center, i+2*n, j+2*n)),
                       np.column_stack((center+1, j+3*n, i+3*n))))
    return vertices, normals, faces


def _sphere(n):
    ring = _circle(n)
    latitudes = n // 2
    angles = np.arange(1, latitudes) * (math.pi / latitudes)
    belts = np.sin(angles)[:, None, None] * ring[None, :, :]
    belts[:, :, 1] = np.cos(angles)[:, None]
    vertices = np.vstack(([0., 1., 0.], belts.reshape(-1, 3), [0., -1., 0.]))
    pole = len(vertices)-1
    i = 1 + np.arange(n)
    j = 1 + np.arange(1, n+1) % n
    faces = [np.column_stack((np.zeros(n, dtype=int), j, i))]
    for lat in range(latitudes - 2):
        a, b = i + n*lat, j + n*lat
        faces.extend((np.column_stack((a, b, b+n)), np.column_stack((a, b+n, a+n))))
    faces.append(np.column_stack((np.full(n, pole), i+pole-1-n, j+pole-1-n)))
    return vertices, vertices.copy(), np.vstack(faces)


def _rotate(degrees):
    x, y, z = np.deg2rad(degrees)
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _linear_rgba(color):
    if not isinstance(color, str) or not _HEX.fullmatch(color):
        raise ValueError("color must be a #RRGGBB string")
    srgb = np.array(list(bytes.fromhex(color[1:])), dtype=np.float64) / 255.
    rgb = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    return np.array([*rgb, 1.], dtype="<f4")


def _unique_keys(obj, allowed):
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    for key in obj:
        if key not in allowed:
            raise ValueError(f"unknown recipe key: {key!r}")


def _text(s, limit):
    if not isinstance(s, str) or not s.strip() or len(s) > limit:
        raise ValueError(f"expected nonempty string of at most {limit} characters")
    s.encode("utf-8")
    return s


def _digest(arrays):
    digest = hashlib.sha256()
    for name in _CORE:
        a = arrays[name]
        digest.update(f"{name}:{a.dtype.str}:{a.shape}:".encode("ascii"))
        digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return digest.hexdigest()


def compile_recipe(recipe: dict) -> tuple[dict, dict]:
    """Compile a declarative object into typed arrays and named spans.

    Output triangles are concatenated, not welded or intersected by a CSG solver.
    """
    _unique_keys(recipe, {"schema", "name", "description", "parts", "labels"})
    if recipe.get("schema") != SCHEMA:
        raise ValueError(f"expected recipe schema {SCHEMA}")
    name = _text(recipe.get("name"), 128)
    parts, labels = recipe.get("parts"), recipe.get("labels", [])
    if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_PARTS:
        raise ValueError(f"parts must be a list with 1 to {MAX_PARTS} entries")
    if not isinstance(labels, list) or len(labels) > 64:
        raise ValueError("labels must be an array of at most 64 strings")
    meta = {"name": name, "units": "m", "up_axis": "Y", "parts": [],
            "labels": [_text(label, 64) for label in labels]}
    if "description" in recipe:
        meta["description"] = _text(recipe["description"], 1024)
    columns = {k: [] for k in _CORE}
    ids = set()
    vo = fo = 0
    for part in parts:
        _unique_keys(part, {"id", "shape", "size", "at", "rotation", "segments", "color"})
        part_id = part.get("id")
        if not isinstance(part_id, str) or not _ID.fullmatch(part_id) or part_id in ids:
            raise ValueError(f"invalid or repeated part id: {part_id!r}")
        ids.add(part_id)
        at = _vec("at", part.get("at", [0, 0, 0]))
        half = _vec("size", part.get("size"), positive=True) * .5
        if half.min() < 5e-9:
            raise ValueError("size components must be at least 1e-8 metres")
        rotate = _rotate(_vec("rotation", part.get("rotation", [0, 0, 0])))
        rgba = _linear_rgba(part.get("color", "#B0B5BD"))
        shape = part.get("shape")
        if shape == "box":
            if "segments" in part:
                raise ValueError("a box does not have segments")
            p, normal, idx = _box()
        elif shape in ("cylinder", "sphere"):
            n = part.get("segments", 24)
            if type(n) is not int or not (8 <= n <= 128 and n % 4 == 0):
                raise ValueError("segments must be a multiple of 4 from 8 to 128")
            p, normal, idx = (_sphere if shape == "sphere" else _cylinder)(n)
        else:
            raise ValueError("shape must be box, cylinder or sphere")
        if vo + len(p) > MAX_VERTICES or fo + len(idx) > MAX_FACES:
            raise ValueError("recipe geometry exceeds vertex or face limits")
        pos = ((p * half) @ rotate.T + at).astype("<f4")
        points = pos.astype(np.float64)
        # Very small primitives at large coordinates can collapse on f32 storage.
        a, b, c = points[idx[:, 0]], points[idx[:, 1]], points[idx[:, 2]]
        area = np.cross(b - a, c - a)
        if np.any(np.all(area == 0, axis=1)):
            raise ValueError(f"part {part_id!r} collapsed at float32 precision")
        normal = (normal / half) @ rotate.T
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        columns["positions"].append(pos)
        columns["indices"].append((idx + vo).astype("<u4"))
        columns["normals"].append(normal.astype("<f4"))
        columns["colors"].append(np.broadcast_to(rgba, (len(pos), 4)))
        meta["parts"].append({"id": part_id, "vertex_start": vo, "vertex_count": len(p),
                              "face_start": fo, "face_count": len(idx)})
        vo += len(p)
        fo += len(idx)
    arrays = {k: np.concatenate(cols).astype(cols[0].dtype, copy=False) for k, cols in columns.items()}
    encoded = json.dumps(recipe, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > MAX_RECIPE_BYTES:
        raise ValueError("recipe exceeds 128 KiB")
    meta["recipe"] = json.loads(encoded)
    meta["recipe_mesh_sha256"] = _digest(arrays)
    return arrays, meta


def extract_recipe(arrays: dict, metadata: dict) -> dict:
    """Extract only an existing recipe for unchanged mesh columns, never infer one."""
    if "recipe" not in metadata or "recipe_mesh_sha256" not in metadata:
        raise ValueError("no embedded MeshTensor recipe; arbitrary meshes are not reversible recipes")
    if not all(k in arrays for k in _CORE) or _digest(arrays) != metadata["recipe_mesh_sha256"]:
        raise ValueError("embedded recipe is stale: mesh columns changed")
    recipe = metadata["recipe"]
    rebuilt, derived = compile_recipe(recipe)
    if derived["parts"] != metadata.get("parts") or not np.array_equal(rebuilt["indices"], arrays["indices"]):
        raise ValueError("embedded recipe does not fit the stored topology or part table")
    for field in ("positions", "normals", "colors"):
        if rebuilt[field].shape != arrays[field].shape or not np.allclose(
                rebuilt[field], arrays[field], rtol=1e-6, atol=1e-8):
            raise ValueError(f"embedded recipe does not fit stored {field}")
    return recipe


def edit_part(arrays, metadata, part_id, patch):
    """Rebuild a verified, recipe-only asset after a small, declarative patch.

    This intentionally refuses enriched or imported meshes: changing topology
    could silently detach training labels or invalidate imported materials.
    """
    original = extract_recipe(arrays, metadata)
    if set(arrays) != set(_CORE):
        raise ValueError("cannot edit recipes with additional tensor columns")
    _, derived = compile_recipe(original)
    if set(metadata) != set(derived) or any(metadata[k] != derived[k]
            for k in metadata if k != "recipe_mesh_sha256"):
        raise ValueError("edit requires standalone recipe metadata; extract the recipe first")
    _unique_keys(patch, {"size", "at", "rotation", "segments", "color"})
    if not patch:
        raise ValueError("empty part edit")
    matches = [p for p in original["parts"] if p["id"] == part_id]
    if len(matches) != 1:
        raise ValueError(f"unknown part: {part_id}")
    parts = [({**p, **patch} if p["id"] == part_id else p) for p in original["parts"]]
    return compile_recipe({**original, "parts": parts})


def read_patch(value):
    """Parse a small JSON object, with no implicit duplicate-key overrides."""
    if len(value.encode("utf-8")) > 4096:
        raise ValueError("part edit exceeds 4096 bytes")
    try:
        return json.loads(value, object_pairs_hook=_pairs)
    except RecursionError as exc:
        raise ValueError("part edit too deeply nested") from exc
