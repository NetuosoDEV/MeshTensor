"""MeshTensor 1.0 meshes and 1.1 scenes: independently readable tensor columns.

The default is a lossless, 64-byte-aligned layout. For a quicker *trusted*
raw mapping, read(..., verify=False) avoids scanning the mapped data. Normal
reads additionally verify selected tensors. inspect() reads no tensor data.
No image codecs, pickle, or ML runtime are required to parse the container.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import tempfile
import zlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

__all__ = ["MeshTensorError", "write", "read", "inspect", "validate",
           "is_scene", "validate_scene", "transform_signs", "SCENE_SCHEMA",
           "MAX_MESHES", "MAX_INSTANCES"]

SCENE_SCHEMA = "mten.scene/1"
MAX_MESHES = 4096
MAX_INSTANCES = 1_000_000

_PREFIX = struct.Struct("<4sHHIIQQ")
_MAGIC = b"MTEN"
_VERSION = (1, 0)
_SCENE_VERSION = (1, 1)
_ALIGN = 64
_MAX_MANIFEST = 1 << 20
_MAX_BYTES = (1 << 31) - 1
_MAX_FIELDS = 256
_MAX_RANK = 8
_CHUNK = 1 << 20
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_DTYPES = frozenset("|b1 |i1 |u1 <u2 <i2 <u4 <i4 <u8 <i8 <f2 <f4 <f8".split())
_ENTRY_KEYS = {"dtype", "shape", "offset", "nbytes", "stored_nbytes", "codec", "crc32"}
_SPAN_KEYS = {"id", "vertex_start", "vertex_count", "face_start", "face_count"}
_U32_MAX = (1 << 32) - 1
_F32_MAX = float(np.finfo("f4").max)


class MeshTensorError(ValueError):
    """A schema constraint or a data integrity check failed."""


def is_scene(metadata):
    """Check the reserved profile marker. This is not a validation pass."""
    value = metadata.get("scene") if isinstance(metadata, dict) else None
    return (isinstance(value, dict) and type(value.get("schema")) is str
            and value["schema"] == SCENE_SCHEMA)


def _require(ok, message):
    if not ok:
        raise MeshTensorError(message)


def _align(n):
    return (n + _ALIGN - 1) & -_ALIGN


def _json_tree(obj, depth=0, room=None):
    _require(depth <= 32, "JSON exceeds the maximum nesting depth")
    # An in-memory metadata tree can reuse the same list or string many
    # times. Bound its *expanded* size before asking json.dumps to copy it.
    # This lower bound counts punctuation and at least one byte per scalar;
    # UTF-8 width, escapes and numeric text are checked exactly on encoding.
    if room is not None:
        if type(obj) in (dict, list):
            room -= max(2, len(obj) + 1)
        else:
            room -= len(obj) + 2 if type(obj) is str else 1
        _require(room >= 0, "manifest exceeds 1 MiB")
    if type(obj) is dict:
        for key, value in obj.items():
            _require(type(key) is str, "JSON keys must be strings")
            _check_text(key)
            if room is not None:
                room -= len(key) + 3  # quotes and colon
            room = _json_tree(value, depth + 1, room)
    elif type(obj) is list:
        for value in obj:
            room = _json_tree(value, depth + 1, room)
    elif type(obj) is str:
        _check_text(obj)
    elif type(obj) is int:
        _require(-(1 << 63) <= obj < 1 << 64, "JSON integer out of range")
    elif type(obj) is float:
        _require(math.isfinite(obj), "non-finite JSON number")
    elif obj is not None and type(obj) is not bool:
        raise MeshTensorError("metadata must use JSON data types")
    return room


def _check_text(value):
    _require(len(value) <= _MAX_MANIFEST, "manifest exceeds 1 MiB")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise MeshTensorError("invalid Unicode scalar in JSON") from exc


def _object(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, "duplicate JSON key")
        obj[key] = value
    return obj


def _integer(text):
    # Bound decimal conversion even on Python builds lacking a digit limit.
    _require(len(text) <= 20, "JSON integer out of range")
    return int(text)


def _serialize(obj, *, metadata_only=False):
    _json_tree(obj, depth=int(metadata_only), room=_MAX_MANIFEST if metadata_only else None)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _exact(stream, size):
    data = stream.read(size)
    _require(len(data) == size, "unexpected end of file")
    return data


def _u(value, limit=_MAX_BYTES):
    return type(value) is int and 0 <= value <= limit


def _tensor_size(name, dtype, shape):
    _require(type(name) is str and _NAME.fullmatch(name), "invalid tensor name")
    _require(type(dtype) is str and dtype in _DTYPES, f"{name}: unsupported dtype")
    _require(type(shape) is list and 1 <= len(shape) <= _MAX_RANK and
             all(_u(n) for n in shape), f"{name}: invalid shape")
    itemsize = np.dtype(dtype).itemsize
    # Even empty NumPy arrays need representable strides for their other axes.
    _require(itemsize * math.prod(max(1, n) for n in shape) <= _MAX_BYTES,
             f"{name}: oversized tensor or strides")
    return itemsize * math.prod(shape)


def _geometry_schema(entries):
    _require("positions" in entries and "indices" in entries,
             "positions and indices are mandatory")
    pos, idx = entries["positions"], entries["indices"]
    n, m = pos["shape"][0], idx["shape"][0]
    _require(n > 0 and pos["shape"] == [n, 3] and pos["dtype"] == "<f4",
             "positions must have shape (N,3) with N>0 and dtype float32")
    _require(idx["shape"] == [m, 3] and idx["dtype"] == "<u4",
             "indices must have shape (M,3) and dtype uint32")
    for name, widths in (("normals", (3,)), ("uv", (2,)), ("colors", (3, 4))):
        if name in entries:
            desc = entries[name]
            _require(desc["dtype"] == "<f4" and
                     any(desc["shape"] == [n, w] for w in widths),
                     f"{name}: expected float32, {n} rows, width in {widths}")
    return n, m


def _scene_schema(entries, metadata, n, m):
    """Validate the entire scene directory before mapping/decoding any field."""
    if not is_scene(metadata):
        return None
    scene = metadata["scene"]
    _require(set(scene) == {"schema", "meshes"}, "unexpected scene keys")
    meshes = scene["meshes"]
    _require(type(meshes) is list and 1 <= len(meshes) <= MAX_MESHES,
             f"scene must have 1 to {MAX_MESHES} meshes")
    names = set()
    v = f = 0
    for i, mesh in enumerate(meshes):
        _require(type(mesh) is dict and set(mesh) == _SPAN_KEYS,
                 f"scene mesh {i}: invalid descriptor keys")
        name = mesh["id"]
        _require(type(name) is str and name.strip() and len(name.encode("utf8")) <= 256
                 and not any(ord(c) < 32 for c in name) and name not in names,
                 f"scene mesh {i}: invalid or duplicate id")
        names.add(name)
        _require(_u(mesh["vertex_start"]) and mesh["vertex_start"] == v
                 and _u(mesh["face_start"]) and mesh["face_start"] == f
                 and _u(mesh["vertex_count"], n - v) and mesh["vertex_count"] > 0
                 and _u(mesh["face_count"], m - f) and mesh["face_count"] > 0,
                 f"scene mesh {i}: invalid vertex or face span")
        v += mesh["vertex_count"]
        f += mesh["face_count"]
    _require((v, f) == (n, m), "scene spans must cover the entire stored geometry")
    _require("instance_mesh_ids" in entries and "instance_transforms" in entries,
             "scene requires instance_mesh_ids and instance_transforms")
    ids, transforms = entries["instance_mesh_ids"], entries["instance_transforms"]
    k = ids["shape"][0]
    _require(ids["dtype"] == "<u4" and ids["shape"] == [k]
             and 1 <= k <= MAX_INSTANCES,
             f"instance_mesh_ids must be uint32[K], 1 <= K <= {MAX_INSTANCES}")
    _require(transforms["dtype"] == "<f4" and transforms["shape"] == [k, 3, 4],
             "instance_transforms must be float32[K,3,4] matching instance_mesh_ids")
    return meshes


def _check_manifest(doc, data_len):
    _require(type(doc) is dict and set(doc) == {"arrays", "metadata", "summary"},
             "unexpected manifest keys")
    _require(type(doc["metadata"]) is dict, "metadata must be an object")
    entries = doc["arrays"]
    _require(type(entries) is dict and 2 <= len(entries) <= _MAX_FIELDS,
             "invalid array count")
    cursor = decoded = 0
    for name in sorted(entries):
        d = entries[name]
        _require(type(d) is dict and set(d) == _ENTRY_KEYS, "invalid array descriptor")
        size = _tensor_size(name, d["dtype"], d["shape"])
        decoded += size
        _require(decoded <= _MAX_BYTES, "decoded data exceeds the format limit")
        _require(_u(d["nbytes"]) and d["nbytes"] == size, f"{name}: size mismatch")
        _require(_u(d["offset"], 1 << 32) and d["offset"] == _align(cursor),
                 f"{name}: invalid offset or ordering")
        _require(_u(d["crc32"], _U32_MAX), f"{name}: invalid checksum field")
        _require(size or d["crc32"] == 0, f"{name}: empty tensor must have zero CRC32")
        stored = d["stored_nbytes"]
        _require(_u(stored), f"{name}: invalid stored size")
        if d["codec"] == "raw":
            _require(stored == size, f"{name}: invalid raw length")
        else:
            _require(d["codec"] in ("zlib", "zlib-shuffle", "zlib-delta32") and 0 < stored < size,
                     f"{name}: invalid codec or compressed length")
            if d["codec"] == "zlib-delta32":
                _require(name in ("positions", "indices"), f"{name}: invalid delta codec")
            if d["codec"] == "zlib-shuffle":
                _require(2 <= size // d["shape"][0] <= 64, f"{name}: invalid row size")
        cursor = d["offset"] + stored
    _require(cursor == data_len, "payload size mismatch")
    n, m = _geometry_schema(entries)
    _scene_schema(entries, doc["metadata"], n, m)
    summary = doc["summary"]
    _require(type(summary) is dict and set(summary) == {"vertices", "triangles", "bounds"}
             and _u(summary["vertices"]) and summary["vertices"] == n
             and _u(summary["triangles"]) and summary["triangles"] == m,
             "inconsistent vertex or triangle count")
    bounds = summary["bounds"]
    _require(type(bounds) is list and len(bounds) == 2 and
             all(type(row) is list and len(row) == 3 and
                 all(type(v) in (int, float) and abs(v) <= _F32_MAX
                     for v in row) for row in bounds)
             and all(lo <= hi for lo, hi in zip(*bounds)), "invalid bounds")


def _header(stream):
    length = os.fstat(stream.fileno()).st_size
    magic, major, minor, size, checksum, start, total = _PREFIX.unpack(
        _exact(stream, _PREFIX.size))
    _require(magic == _MAGIC and (major, minor) in (_VERSION, _SCENE_VERSION),
             "expected MeshTensor 1.0 mesh or 1.1 scene")
    _require(0 < size <= _MAX_MANIFEST, "invalid manifest size")
    _require(start == _align(_PREFIX.size + size) and start <= total == length,
             "invalid file size or data start")
    data = _exact(stream, size)
    _require(zlib.crc32(data) == checksum, "manifest CRC32 mismatch")
    pad = _exact(stream, start - _PREFIX.size - size)
    _require(not any(pad), "nonzero manifest padding")
    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=_object, parse_int=_integer)
    except MeshTensorError:
        raise
    except (ValueError, RecursionError) as exc:
        raise MeshTensorError("invalid UTF-8 JSON manifest") from exc
    _json_tree(doc)
    _check_manifest(doc, total - start)
    _require(is_scene(doc["metadata"]) == ((major, minor) == _SCENE_VERSION),
             "scene schema and wire version disagree")
    return doc, start


def inspect(path):
    """Read only the structural manifest. Use validate() to verify its claims."""
    with open(path, "rb") as stream:
        return _header(stream)[0]


def _raw_view(a):
    # Flatten first: cast('B') on multidimensional zero-sized views can fail.
    return memoryview(a.reshape(-1)).cast("B")


def _bounds(a):
    # Reducing each component separately avoids the slow 3-wide reduction.
    # Normalise the sign of zero only in JSON, never in the tensor.
    return [[float(x.min()) or 0.0 for x in a.T],
            [float(x.max()) or 0.0 for x in a.T]]


def _exact_det(matrix):
    """Sign/zero test without a tolerance; all binary32 inputs are dyadic."""
    rationals = [float(x).as_integer_ratio() for x in matrix.flat]
    scale = max(denom for _, denom in rationals)  # all powers of two
    a, b, c, d, e, f, g, h, i = (num * (scale // denom) for num, denom in rationals)
    return a * (e*i - f*h) - b * (d*i - f*g) + c * (d*h - e*g)


def _check_transforms(transforms, signs=None):
    # Only the 3x3 linear part affects invertibility. Three binary32 factors
    # never overflow or underflow binary64. Guard cancellation by recomputing
    # ambiguous determinants exactly instead of rejecting valid small scales.
    for start in range(0, len(transforms), 8192):
        rows = transforms[start:start + 8192]
        _require(np.isfinite(rows).all(), "instance_transforms: non-finite values")
        block = np.asarray(rows[:, :, :3], dtype=np.float64)
        (a, b, c), (d, e, f), (g, h, i) = block.transpose(1, 2, 0)
        terms = (a*e*i, b*f*g, c*d*h, c*e*g, b*d*i, a*f*h)
        det = sum(terms[:3]) - sum(terms[3:])
        error = (8 * np.finfo(np.float64).eps) * sum(abs(t) for t in terms)
        for row in np.flatnonzero(abs(det) <= error):
            exact = _exact_det(block[row])
            _require(exact != 0,
                     f"instance_transforms[{start + row}]: singular affine transform")
            det[row] = 1 if exact > 0 else -1
        if signs is not None:
            signs[start:start + len(rows)] = np.sign(det)


def transform_signs(transforms):
    """Validate float32[K,3,4] and return int8 orientations (+1 or −1).

    Negative values identify reflections, e.g. for mesh winding correction.
    This does not certify that a downstream inverse is well conditioned.
    """
    _require(isinstance(transforms, np.ndarray) and not np.ma.isMaskedArray(transforms)
             and transforms.dtype.newbyteorder("<").str == "<f4"
             and transforms.ndim == 3 and transforms.shape[1:] == (3, 4)
             and 1 <= len(transforms) <= MAX_INSTANCES,
             "expected float32[K,3,4] affine transforms within the scene count limit")
    signs = np.empty(len(transforms), dtype=np.int8)
    _check_transforms(np.asarray(transforms), signs)
    return signs


def _check_values(name, a, n, meshes=None):
    if name == "indices" and a.size:
        if meshes is None:
            _require(int(a.max()) < n, "index outside the vertex array")
        else:
            for i, mesh in enumerate(meshes):
                v, f = mesh["vertex_start"], mesh["face_start"]
                faces = a[f:f + mesh["face_count"]]
                _require(v <= int(faces.min()) and int(faces.max()) < v + mesh["vertex_count"],
                         f"scene mesh {i}: index outside its vertex span")
    if name == "instance_mesh_ids" and meshes is not None:
        _require(int(a.max()) < len(meshes), "instance_mesh_ids: unknown mesh reference")
    if name == "instance_transforms" and meshes is not None:
        _check_transforms(a)
        return
    if a.dtype.kind in "fb":
        flat = a.reshape(-1)
        for i in range(0, flat.size, _CHUNK):
            part = flat[i:i + _CHUNK]
            if a.dtype.kind == "f":
                _require(np.isfinite(part).all(), f"{name}: non-finite values")
            else:
                _require((part.view("u1") <= 1).all(), f"{name}: invalid boolean")


def _preflight(arrays, metadata):
    """Reject schema, count and stride errors before making contiguous copies."""
    _require(type(metadata) is dict, "metadata must be an object")
    _require(len(_serialize(metadata, metadata_only=True)) <= _MAX_MANIFEST,
             "manifest exceeds 1 MiB")
    _require(isinstance(arrays, Mapping) and 2 <= len(arrays) <= _MAX_FIELDS,
             "expected a mapping of 2 to 256 tensors")
    source, entries = {}, {}
    total = 0
    for key, value in arrays.items():
        _require(not np.ma.isMaskedArray(value), "masked arrays require a separate mask")
        try:
            a = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MeshTensorError("invalid tensor value") from exc
        _require(not a.dtype.metadata, "store dtype annotations in metadata explicitly")
        dtype = a.dtype.newbyteorder("<")
        shape = list(a.shape)
        size = _tensor_size(key, dtype.str, shape)
        total += size
        _require(total <= _MAX_BYTES, "decoded data exceeds the format limit")
        source[key] = a
        entries[key] = {"shape": shape, "dtype": dtype.str, "nbytes": size}
    n, m = _geometry_schema(entries)
    return source, entries, n, m, _scene_schema(entries, metadata, n, m)


def _normalize(arrays, metadata):
    normalized, entries, n, m, meshes = _preflight(arrays, metadata)
    for name, source in normalized.items():
        a = np.ascontiguousarray(source, dtype=entries[name]["dtype"])
        _check_values(name, a, n, meshes)
        normalized[name] = a
    return normalized, entries, {"vertices": n, "triangles": m,
                                 "bounds": _bounds(normalized["positions"])}


def validate_scene(arrays, metadata):
    """Verify an in-memory scene without flattening or writing it to disk.

    Requires all four core columns. Checks any supplied optional arrays against
    core rules; profiles such as GLB may impose additional constraints.
    """
    _require(is_scene(metadata), f"expected a {SCENE_SCHEMA} scene")
    source, entries, n, _, meshes = _preflight(arrays, metadata)
    for name, value in source.items():
        _check_values(name, np.ascontiguousarray(value, dtype=entries[name]["dtype"]),
                      n, meshes)


def _planes(a, delta):
    """Yield plane segments without copying the whole tensor into scratch RAM."""
    if not delta:
        for plane in a.reshape(-1).view("u1").reshape(len(a), -1).T:
            for pos in range(0, len(plane), _CHUNK):
                yield plane[pos:pos + _CHUNK].tobytes()
        return
    # Subtract the *bit patterns* modulo 2**32, including for float32.
    # Per-component scratch for small arrays; tile even when one lane is huge.
    for component in a.view("<u4").T:
        if len(component) <= _CHUNK:
            lane = component.copy()
            lane[1:] -= component[:-1]
            for plane in lane.view("u1").reshape(-1, 4).T:
                yield plane.tobytes()
        else:
            for byte in range(4):
                for pos in range(0, len(component), _CHUNK):
                    lane = component[pos:pos + _CHUNK].copy()
                    lane[1:] -= component[pos:pos + len(lane) - 1]
                    if pos:
                        lane[:1] -= component[pos - 1:pos]
                    yield lane.view("u1")[byte::4].tobytes()


def _deflate(a, dest, kind):
    encoder = zlib.compressobj(level=4)
    start = dest.tell()
    if kind == "zlib":
        raw = _raw_view(a)
        for pos in range(0, len(raw), _CHUNK):
            dest.write(encoder.compress(raw[pos:pos + _CHUNK]))
    else:
        for plane in _planes(a, kind == "zlib-delta32"):
            dest.write(encoder.compress(plane))
    dest.write(encoder.flush())
    return dest.tell() - start


def _pack(name, a, dest, directory):
    """Keep raw on ties. Try reversible deltas on the two mesh core columns."""
    if a.nbytes < 64:
        return "raw", a.nbytes
    start = dest.tell()
    kind = "zlib-shuffle" if 2 <= a.nbytes // len(a) <= 64 else "zlib"
    packed = _deflate(a, dest, kind)
    if name in ("positions", "indices"):
        with tempfile.SpooledTemporaryFile(max_size=8 << 20, dir=directory) as other:
            delta_size = _deflate(a, other, "zlib-delta32")
            if delta_size < min(packed, a.nbytes):
                dest.seek(start)
                dest.truncate()
                other.seek(0)
                shutil.copyfileobj(other, dest, _CHUNK)
                return "zlib-delta32", delta_size
    if packed >= a.nbytes:
        dest.seek(start)
        dest.truncate()
        return "raw", a.nbytes
    return kind, packed


def _emit_payload(stream, arrays, entries, spool):
    cursor = 0
    for name in sorted(entries):
        d = entries[name]
        stream.write(bytes(d["offset"] - cursor))
        if d["codec"] == "raw":
            stream.write(_raw_view(arrays[name]))
        else:
            remaining = d["stored_nbytes"]
            while remaining:
                chunk = _exact(spool, min(remaining, _CHUNK))
                stream.write(chunk)
                remaining -= len(chunk)
        cursor = d["offset"] + d["stored_nbytes"]


def _layout(entries, metadata, summary, cursor):
    doc = {"arrays": entries, "metadata": metadata, "summary": summary}
    _check_manifest(doc, cursor)
    data = _serialize(doc)
    start = _align(_PREFIX.size + len(data))
    # Saving bytes inside one column may save no space after padding; a longer
    # codec tag can even push the header into another alignment block. Only
    # construct a second layout when raw has a chance of fitting or winning.
    if ((len(data) > _MAX_MANIFEST or
         sum(d["nbytes"] for d in entries.values()) <= start + cursor)
            and any(d["codec"] != "raw" for d in entries.values())):
        raw_entries, end = {}, 0
        for name in sorted(entries):
            d = entries[name]
            offset = _align(end)
            raw_entries[name] = dict(d, offset=offset, stored_nbytes=d["nbytes"], codec="raw")
            end = offset + d["nbytes"]
        raw_data = _serialize(dict(doc, arrays=raw_entries))
        raw_start = _align(_PREFIX.size + len(raw_data))
        if len(raw_data) <= _MAX_MANIFEST and (
                len(data) > _MAX_MANIFEST or raw_start + end <= start + cursor):
            return raw_entries, raw_data, raw_start, end
    _require(len(data) <= _MAX_MANIFEST, "manifest exceeds 1 MiB")
    return entries, data, start, cursor


def write(path, arrays, metadata=None, *, compression="none"):
    """Atomically write a mesh or a scene. 'zlib' compresses per column.

    Only metadata.scene.schema == "mten.scene/1" activates the 1.1 profile.
    Standard fields are typed strictly: no silent narrowing or quantization.
    Compact falls back to raw when the whole file would not shrink.
    The caller must not modify the arrays during serialization.
    """
    _require(compression in ("none", "zlib"), "expected compression='none' or 'zlib'")
    path = Path(path)
    metadata = {} if metadata is None else metadata
    arrays, entries, summary = _normalize(arrays, metadata)
    version = _SCENE_VERSION if is_scene(metadata) else _VERSION
    cursor = 0
    spool = None
    stage = None
    try:
        if compression == "zlib":
            spool = tempfile.SpooledTemporaryFile(max_size=8 << 20, dir=path.parent)
        for name in sorted(entries):
            d, a = entries[name], arrays[name]
            kind, stored = _pack(name, a, spool, path.parent) if spool is not None else ("raw", a.nbytes)
            cursor = _align(cursor)
            d.update(offset=cursor, codec=kind, stored_nbytes=stored, crc32=zlib.crc32(_raw_view(a)))
            cursor += stored
        if spool is not None:
            spool.seek(0)
        entries, data, start, cursor = _layout(entries, metadata, summary, cursor)
        prefix = _PREFIX.pack(_MAGIC, *version, len(data), zlib.crc32(data),
                              start, start + cursor)
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as out:
            stage = Path(out.name)
            out.write(prefix)
            out.write(data)
            out.write(bytes(start - _PREFIX.size - len(data)))
            _emit_payload(out, arrays, entries, spool)
            _require(out.tell() == start + cursor, "short write")
        os.replace(stage, path)
        stage = None
    finally:
        if spool is not None:
            spool.close()
        if stage is not None:
            stage.unlink(missing_ok=True)


def _inflate(stream, d, out):
    """Expand exactly one bounded zlib stream, optionally scattering byte planes."""
    dec = zlib.decompressobj()
    size = d["nbytes"]
    remaining, cursor = d["stored_nbytes"], 0
    raw = _raw_view(out)
    shuffled = d["codec"] in ("zlib-shuffle", "zlib-delta32")
    if shuffled:
        rows = len(out)
        planes = out.reshape(-1).view("u1").reshape(rows, -1).T
    try:
        while remaining or dec.unconsumed_tail:
            block = dec.unconsumed_tail
            if not block:
                block = _exact(stream, min(_CHUNK, remaining))
                remaining -= len(block)
            part = dec.decompress(block, min(_CHUNK, size - cursor + 1))
            end = cursor + len(part)
            _require(end <= size, "zlib stream exceeds declared size")
            _require(not dec.unused_data and not (dec.eof and remaining),
                     "trailing or concatenated zlib stream")
            if shuffled:
                src = np.frombuffer(part, dtype="u1")
                first = cursor
                while cursor < end:
                    lane, row = divmod(cursor, rows)
                    count = min(rows - row, end - cursor)
                    planes[lane, row:row + count] = src[cursor - first:cursor - first + count]
                    cursor += count
            else:
                raw[cursor:end] = part
                cursor = end
    except zlib.error as exc:
        raise MeshTensorError("invalid zlib payload") from exc
    _require(dec.eof and cursor == size, "incomplete zlib stream")
    if d["codec"] == "zlib-delta32":
        words = out.view("<u4")
        np.cumsum(words, axis=0, dtype=np.uint32, out=words)


def _column(stream, name, desc, start, prev, mmap, verify, summary, meshes):
    offset = start + desc["offset"]
    if verify and desc["offset"] != prev:
        stream.seek(start + prev)
        _require(not any(_exact(stream, desc["offset"] - prev)), f"{name}: nonzero padding")
    dtype, shape = np.dtype(desc["dtype"]), tuple(desc["shape"])
    if mmap and desc["codec"] == "raw" and desc["nbytes"]:
        a = np.memmap(stream, mode="r", offset=offset, dtype=dtype, shape=shape)
    else:
        stream.seek(offset)
        a = np.empty(shape, dtype=dtype)
        if desc["codec"] == "raw":
            _require(stream.readinto(_raw_view(a)) == a.nbytes, f"{name}: truncated column")
        else:
            _inflate(stream, desc, a)
    if verify:
        _require(zlib.crc32(_raw_view(a)) == desc["crc32"], f"{name}: CRC32 mismatch")
        _check_values(name, a, summary["vertices"], meshes)
        if name == "positions":
            _require(_bounds(a) == summary["bounds"], "position bounds mismatch")
    return a


def _load(path, mmap, verify, fields, keep, max_bytes, scene):
    _require(scene is None or type(scene) is bool, "scene must be True, False or None")
    _require(max_bytes is None or (type(max_bytes) is int and max_bytes >= 0),
             "max_bytes must be a nonnegative integer or None")
    with open(path, "rb") as stream:
        doc, start = _header(stream)
        has_scene = is_scene(doc["metadata"])
        if scene is not None:
            _require(scene == has_scene,
                     "expected an instanced scene" if scene else "expected a flat mesh, got a scene")
        meshes = doc["metadata"]["scene"]["meshes"] if has_scene else None
        entries = doc["arrays"]
        if fields is None:
            selected = entries.keys()
        else:
            _require(not isinstance(fields, str), "pass a sequence of field names")
            try:
                selected = set(fields)
            except TypeError as exc:
                raise MeshTensorError("invalid field selection") from exc
            _require(selected <= entries.keys(), "unknown field requested")
        if max_bytes is not None:
            needed = sum(entries[key]["nbytes"] for key in selected)
            _require(needed <= max_bytes,
                     f"selected columns require {needed} decoded bytes, max_bytes={max_bytes}")
        arrays, prev = {}, 0
        for name in sorted(entries):
            d = entries[name]
            if name in selected:
                col = _column(stream, name, d, start, prev, mmap, verify, doc["summary"], meshes)
                if keep:
                    arrays[name] = col
                del col
            prev = d["offset"] + d["stored_nbytes"]
    return arrays, doc["metadata"]


def read(path, *, mmap=True, verify=True, fields=None, max_bytes=None, scene=None):
    """Return (arrays, metadata); fields limits array access, never the metadata.

    Nonempty raw tensors are read-only memmaps if requested. Their mappings live
    as long as the arrays. Compressed tensors and empty arrays are materialized.
    verify=False skips payload integrity and value checks, NOT structure checks.
    max_bytes caps selected decoded column bytes, including mappings, before any
    array access. scene=True/False requires a scene/flat mesh; None allows both.
    """
    return _load(path, mmap, verify, fields, True, max_bytes, scene)


def validate(path, *, max_bytes=None):
    """Check all columns one at a time; max_bytes caps their total decoded size."""
    _load(path, True, True, None, False, max_bytes, None)
