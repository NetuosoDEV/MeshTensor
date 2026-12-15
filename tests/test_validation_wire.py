"""Independent MeshTensor v1 conformance probes; no package internals used."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np

HEADER = struct.Struct("<4sHHIIQQ")
INDEX_DATA = struct.pack("<3I", 0, 1, 2)
POINT_DATA = struct.pack("<9f", 0, 0, -0., 1, 0, 0, 0, 1, 0)
BODY = INDEX_DATA + bytes(52) + POINT_DATA


def reference_manifest():
    # Deliberately hard-coded, including decoded CRCs, no codec writer calls.
    return {
        "arrays": {
            "indices": {"dtype": "<u4", "shape": [1, 3], "offset": 0,
                        "nbytes": 12, "stored_nbytes": 12, "codec": "raw", "crc32": 494276218},
            "positions": {"dtype": "<f4", "shape": [3, 3], "offset": 64,
                          "nbytes": 36, "stored_nbytes": 36, "codec": "raw", "crc32": 629752124},
        },
        "metadata": {"name": "△"},
        "summary": {"vertices": 3, "triangles": 1, "bounds": [[0., 0., 0.], [1., 1., 0.]]},
    }


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def reference_file(manifest=None, body=BODY, *, version=(1, 0), encoded=None):
    """Interchange vector for third-party readers, including a negative-zero bit."""
    if encoded is None:
        encoded = compact_json(reference_manifest() if manifest is None else manifest)
    base = (HEADER.size + len(encoded) + 63) // 64 * 64
    head = HEADER.pack(b"MTEN", *version, len(encoded), zlib.crc32(encoded), base, base + len(body))
    return (head + encoded).ljust(base, b"\0") + body


def delta32(data, *, inverse=False):
    """LE words, independent channels, wrap modulo 2**32; no float subtraction."""
    previous = (0, 0, 0)
    out = bytearray()
    for row in struct.iter_unpack("<3I", data):
        result = tuple((x + p if inverse else x - p) & 0xFFFFFFFF
                       for x, p in zip(row, previous))
        out.extend(struct.pack("<3I", *result))
        previous = result if inverse else row
    return bytes(out)


class Conformance(unittest.TestCase):
    def setUp(self):
        from meshtensor import codec
        self.c = codec
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "spec.mten"

    def test_independent_raw_reference(self):
        image = reference_file()
        self.assertEqual(hashlib.sha256(image).hexdigest(),
                         "841a34c057dabc2c92e7c3423a280259da4fecf1e020d8863b6c07d2637cd37c")
        example = Path(__file__).resolve().parents[1] / "examples" / "triangle.mten"
        if example.exists():  # Source checkout, not required by a standalone reader.
            self.assertEqual(example.read_bytes(), image)
        self.path.write_bytes(image)
        self.c.validate(self.path)
        self.assertEqual(self.c.inspect(self.path), reference_manifest())
        for mmap in (False, True):
            arrays, meta = self.c.read(self.path, mmap=mmap)
            self.assertEqual(meta, {"name": "△"})
            self.assertEqual(arrays["indices"].tobytes(), INDEX_DATA)
            self.assertEqual(arrays["positions"].tobytes(), POINT_DATA)

    def test_independent_compressed_references(self):
        # Encode a grid of repeated Y and Z values using only struct and zlib.
        points = b"".join(struct.pack("<3f", i, 1., 2.) for i in range(128))
        for mode in ("zlib", "zlib-shuffle"):
            with self.subTest(mode=mode):
                payload = (points if mode == "zlib"
                           else b"".join(points[lane::12] for lane in range(12)))
                packed = zlib.compress(payload)
                self.assertLess(len(packed), len(points))
                doc = reference_manifest()
                doc["arrays"]["positions"].update(
                    shape=[128, 3], nbytes=len(points), stored_nbytes=len(packed),
                    codec=mode, crc32=zlib.crc32(points))
                doc["summary"].update(vertices=128, bounds=[[0., 1., 2.], [127., 1., 2.]])
                self.path.write_bytes(reference_file(doc, BODY[:64] + packed))
                self.c.validate(self.path)
                arrays, _ = self.c.read(self.path, mmap=False)
                self.assertEqual(arrays["positions"].tobytes(), points)

    def test_delta32_reference(self):
        # Repeated sign changes, negative zero and descending indices exercise
        # wraparound on both columns, with an independently built first row.
        raw = {"indices": struct.pack("<6I", 2, 0, 1, 0, 2, 1) * 64,
               "positions": POINT_DATA * 64}
        doc, body = reference_manifest(), b""
        doc["summary"].update(vertices=192, triangles=128)
        for name, data in raw.items():
            body += bytes(-len(body) % 64)
            words = delta32(data)
            packed = zlib.compress(b"".join(words[i::12] for i in range(12)))
            doc["arrays"][name].update(
                offset=len(body), shape=[len(data) // 12, 3], nbytes=len(data),
                stored_nbytes=len(packed), codec="zlib-delta32", crc32=zlib.crc32(data))
            body += packed
        self.path.write_bytes(reference_file(doc, body))
        self.c.validate(self.path)
        arrays, _ = self.c.read(self.path)
        for name, data in raw.items():
            self.assertEqual(arrays[name].tobytes(), data)

    def check_wire(self, data, expected, metadata):
        magic, major, minor, size, crc, base, total = HEADER.unpack_from(data)
        self.assertEqual((magic, major, minor), (b"MTEN", 1, 0))
        self.assertEqual(total, len(data))
        document = data[HEADER.size:HEADER.size + size]
        self.assertEqual(zlib.crc32(document), crc)
        manifest = json.loads(document)
        self.assertEqual(compact_json(manifest), document)
        self.assertEqual(manifest["metadata"], metadata)
        self.assertEqual(sorted(manifest["arrays"]), sorted(expected))
        self.assertEqual(base, (HEADER.size + size + 63) // 64 * 64)
        self.assertEqual(data[HEADER.size + size:base].strip(b"\0"), b"")
        pos = expected["positions"]
        summary = manifest["summary"]
        self.assertEqual(summary["vertices"], len(pos))
        self.assertEqual(summary["triangles"], len(expected["indices"]))
        self.assertEqual(summary["bounds"], [pos.min(0).tolist(), pos.max(0).tolist()])
        cursor = base
        for name in sorted(expected):
            d, array = manifest["arrays"][name], expected[name]
            self.assertEqual(d["shape"], list(array.shape))
            self.assertEqual(d["dtype"], array.dtype.newbyteorder("<").str)
            start = base + d["offset"]
            self.assertEqual(start, (cursor + 63) // 64 * 64)
            self.assertEqual(data[cursor:start].strip(b"\0"), b"")
            cursor = start + d["stored_nbytes"]
            block = data[start:cursor]
            self.assertIn(d["codec"], ("raw", "zlib", "zlib-shuffle", "zlib-delta32"))
            if d["codec"] != "raw":
                self.assertLess(len(block), d["nbytes"])
                block = zlib.decompress(block)
                if d["codec"] in ("zlib-shuffle", "zlib-delta32"):
                    rows = d["shape"][0]
                    # Inverse byte-lane shuffle without using the codec's NumPy reshape.
                    block = b"".join(block[i::rows] for i in range(rows))
                if d["codec"] == "zlib-delta32":
                    self.assertIn(name, ("positions", "indices"))
                    block = delta32(block, inverse=True)
            self.assertEqual(len(block), d["nbytes"])
            self.assertEqual(zlib.crc32(block), d["crc32"])
            self.assertEqual(block, array.astype(d["dtype"], copy=False).tobytes())
        self.assertEqual(cursor, total)

    def test_generated_conformance(self):
        # Geometry spans zero faces, isolated vertices, degenerate faces, endian
        # conversion and strided views. Face ordering and winding must not change.
        rng = np.random.default_rng(6001)
        for case in range(24):
            n, m = 1 + case * 7, (0 if case % 6 == 0 else 11 * case)
            arrays = {
                "positions": rng.uniform(-8, 8, (n, 6)).astype(">f4")[:, 1::2],
                "indices": rng.integers(n, size=(m, 3), dtype=np.uint32),
                "feature.0": rng.normal(size=(n, 5)).astype("<f2"),
                "label": rng.integers(-8, 8, size=n, dtype=np.int16),
                "visible": rng.random(n) > 0.5,
                "extra": np.zeros((3, 8, 2), dtype=np.float64),
            }
            arrays["positions"][0, 0] = -0.
            if case % 2 == 0:
                arrays["uv"] = rng.random((n, 2), dtype=np.float32)
                arrays["normals"] = np.tile(np.array([0, 1, 0], dtype="<f4"), (n, 1))
            if case % 3 == 0:
                arrays["colors"] = rng.random((n, 3 + case % 2), dtype=np.float32)
            if case % 4 == 0:
                arrays["zero_tail"] = np.empty((0, 3), dtype=np.uint8)
            metadata = {"name": "тест 🧊", "case": case, "tags": ["α", None, False]}
            for mode in ("none", "zlib"):
                with self.subTest(case=case, mode=mode):
                    first = self.path.with_name(f"{mode}{case}.mten")
                    second = first.with_suffix(".again.mten")
                    self.c.write(first, arrays, metadata, compression=mode)
                    self.c.write(second, dict(reversed(list(arrays.items()))),
                                 dict(reversed(list(metadata.items()))), compression=mode)
                    blob = first.read_bytes()
                    self.assertEqual(hashlib.sha256(blob).digest(),
                                     hashlib.sha256(second.read_bytes()).digest())
                    self.check_wire(blob, arrays, metadata)
                    self.c.validate(first)
                    loaded, meta = self.c.read(first, mmap=False)
                    self.assertEqual(meta, metadata)
                    self.assertEqual(set(loaded), set(arrays))
                    for key, value in loaded.items():
                        original = arrays[key].astype(arrays[key].dtype.newbyteorder("<"), copy=False)
                        self.assertEqual(original.shape, value.shape)
                        self.assertEqual(original.dtype, value.dtype)
                        self.assertEqual(original.tobytes(), value.tobytes())
                    subset, _ = self.c.read(first, fields=["positions"], mmap=True)
                    self.assertEqual(set(subset), {"positions"})
                    self.assertEqual(subset["positions"].tobytes(), loaded["positions"].tobytes())
                    del subset

    def test_scalar_type_extremes(self):
        # All portable tensor scalars, including values that cannot be promoted
        # to a JSON double and back safely. Only the descriptors belong in JSON.
        fields = {"positions": np.eye(3, dtype="<f4"),
                  "indices": np.array([[0, 1, 2]], dtype="<u4"),
                  "mask": np.array([False, True] * 32)}
        for dtype in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8"):
            if dtype[0] == "f":
                info = np.finfo(dtype)
                values = [info.min, info.max, -0., info.smallest_subnormal]
            else:
                info = np.iinfo(dtype)
                values = [info.min, info.max, 0, 1]
            fields[dtype] = np.array(values * 32, dtype=">" + dtype).reshape(-1, 4)[:, ::-1]
        for mode in ("none", "zlib"):
            self.c.write(self.path, fields, compression=mode)
            self.check_wire(self.path.read_bytes(), fields, {})
            decoded, _ = self.c.read(self.path, mmap=False)
            for key, original in fields.items():
                little = original.dtype.newbyteorder("<")
                self.assertEqual(decoded[key].dtype.str, little.str)
                self.assertEqual(decoded[key].tobytes(), original.astype(little).tobytes())

    def test_reject_header_and_layout_errors(self):
        good = reference_file()
        def byte_change(at):
            return good[:at] + bytes([good[at] ^ 1]) + good[at + 1:]
        for name, invalid in [
            ("short header", good[:20]), ("wrong magic", byte_change(0)),
            ("major", reference_file(version=(2, 0))), ("minor", reference_file(version=(1, 1))),
            ("manifest crc", byte_change(12)), ("truncated column", good[:-1]),
            ("trailing bytes", good + bytes(3)), ("payload crc", byte_change(-4)),
            ("nonzero column padding", byte_change(-37)),
            ("missing mandatory arrays", reference_file({})),
        ]:
            with self.subTest(name=name):
                self.path.write_bytes(invalid)
                with self.assertRaises(self.c.MeshTensorError):
                    self.c.validate(self.path)

    def test_reject_semantic_errors_with_correct_crc(self):
        def invalid(name, doc, data=BODY):
            with self.subTest(name=name):
                self.path.write_bytes(reference_file(doc, data))
                with self.assertRaises(self.c.MeshTensorError):
                    self.c.validate(self.path)

        for key, bad in (("offset", 63), ("nbytes", 32), ("codec", "unspecified"),
                         ("shape", [3, 2]), ("dtype", "<i4")):
            doc = reference_manifest()
            doc["arrays"]["positions"][key] = bad
            invalid(key, doc)
        for key, bad in (("vertices", 4), ("triangles", 2), ("bounds", [[0, 0, 0], [2, 1, 0]])):
            doc = reference_manifest()
            doc["summary"][key] = bad
            invalid(key, doc)
        doc = reference_manifest()
        idx = struct.pack("<3I", 0, 1, 3)
        doc["arrays"]["indices"]["crc32"] = zlib.crc32(idx)
        invalid("vertex out of range", doc, idx + BODY[12:])
        for value in (np.nan, np.inf, -np.inf):
            doc = reference_manifest()
            pts = struct.pack("<f", value) + POINT_DATA[4:]
            doc["arrays"]["positions"]["crc32"] = zlib.crc32(pts)
            invalid(str(value), doc, BODY[:64] + pts)

    def test_partial_read_is_not_a_whole_file_check(self):
        good = reference_file()
        body_error = good[:-1] + bytes([good[-1] ^ 1])
        self.path.write_bytes(body_error)
        # The unaffected index stream is readable and its raw mapping is read-only.
        self.assertEqual(self.c.inspect(self.path), reference_manifest())
        columns, _ = self.c.read(self.path, fields=("indices",), mmap=True)
        self.assertEqual(set(columns), {"indices"})
        self.assertIsInstance(columns["indices"], np.memmap)
        self.assertFalse(columns["indices"].flags.writeable)
        self.assertEqual(columns["indices"].tobytes(), INDEX_DATA)
        with self.assertRaises(self.c.MeshTensorError):
            self.c.read(self.path, fields=("positions",), mmap=False)
        with self.assertRaises(self.c.MeshTensorError):
            self.c.validate(self.path)

    def test_metadata_and_field_limits(self):
        arrays = {"positions": np.eye(3, dtype="<f4"),
                  "indices": np.array([[0, 1, 2]], dtype="<u4")}
        # Boundary values are tiny in memory; no large tensor allocation is needed.
        accepted = {"i": -(2**63), "u": 2**64 - 1, "tag": "🧊"}
        fields = dict(arrays, **{"x" * 64: np.zeros((1,) * 8, dtype="<f4")})
        fields.update({f"value{i}": np.zeros(1, dtype="u1") for i in range(253)})
        self.c.write(self.path, fields, accepted)
        self.c.validate(self.path)
        image = self.path.read_bytes()
        for msg, meta, cols in [
            ("integer", {"label": 2**64}, arrays),
            ("finite", {"weight": np.inf}, arrays),
            ("manifest", {"notes": " " * (1 << 20)}, arrays),
            ("fields", accepted, dict(fields, extra=np.zeros(1, dtype="u1"))),
        ]:
            with self.subTest(limit=msg):
                with self.assertRaises(self.c.MeshTensorError):
                    self.c.write(self.path, cols, meta)
                self.assertEqual(self.path.read_bytes(), image)

    def test_reject_wrong_input_shape_and_finiteness(self):
        pos = np.eye(3, dtype="<f4")
        idx = np.asarray([[0, 1, 2]], dtype="<u4")
        for name, bad in [
            ("positions", pos[:0]), ("positions", pos[:, :2]),
            ("positions", np.full((3, 3), np.nan, dtype="<f4")),
            ("indices", idx + 1), ("indices", idx.T),
            ("normals", pos[:2]), ("colors", pos[:, :2]), ("uv", pos),
            ("weights", np.asarray([np.inf], dtype="<f8")),
            ("features", np.zeros((1,) * 9, dtype="i1")),
            ("x" * 65, np.zeros(3, dtype="<f4")),
        ]:
            with self.subTest(field=name, shape=bad.shape):
                arrays = {"positions": pos, "indices": idx}
                arrays[name] = bad
                with self.assertRaises(self.c.MeshTensorError):
                    self.c.write(self.path, arrays)


if __name__ == "__main__":
    unittest.main()
