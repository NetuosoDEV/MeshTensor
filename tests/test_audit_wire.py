"""Compatibility probes for 1.0 data, the scene envelope and exact read budgets.

The fixture builder is deliberately small and independent of meshtensor.codec.
No oversized tensor allocations or downloads are needed.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import numpy as np

from meshtensor import codec
from tests.test_validation_wire import HEADER, POINT_DATA, INDEX_DATA, reference_file


def two_meshes():
    """Two distinct triangles; first drawn mesh is not the first mesh in storage."""
    s = 2.0 ** -0.5
    arrays = {
        "positions": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1],
                               [0, 0, 0], [0, 0, 2], [2, 0, 0]], dtype="<f4"),
        "indices": np.array([[0, 1, 2], [3, 4, 5]], dtype="<u4"),
        "normals": np.array([[0, -s, s]] * 3 + [[0, 1, 0]] * 3, dtype="<f4"),
        "tangents": np.array([[1, 0, 0, 1]] * 3 + [[0, 0, 1, -1]] * 3, dtype="<f4"),
        "instance_mesh_ids": np.array([1, 0, 0], dtype="<u4"),
        "instance_transforms": np.array([
            [[1, 0, 0, 10], [0, 1, 0, -1], [0, 0, 1, 0]],
            [[-2, 0, 0, 1], [0, 3, 0, 2], [0, 0, .5, 3]],
            [[0, -1, 0, 3], [1, 0, 0, -2], [0, 0, 1, 0]],
        ], dtype="<f4"),
    }
    meshes = [{"id": label, "vertex_start": i * 3, "vertex_count": 3,
               "face_start": i, "face_count": 1}
              for i, label in enumerate(("slope", "ground"))]
    return arrays, {"scene": {"schema": "mten.scene/1", "meshes": meshes}}


def wire(arrays, metadata, *, minor=1, modify=None):
    """One independent raw encoder; header order intentionally differs from disk order."""
    body = bytearray()
    entries = {}
    for name in sorted(arrays):
        a = arrays[name]
        raw = a.tobytes()
        body += bytes(-len(body) % 64)
        entries[name] = dict(shape=list(a.shape), dtype=a.dtype.str, offset=len(body),
                             nbytes=len(raw), stored_nbytes=len(raw),
                             crc32=zlib.crc32(raw), codec="raw")
        body += raw
    pos = arrays["positions"]
    doc = {"metadata": metadata, "arrays": dict(reversed(list(entries.items()))),
           "summary": {"vertices": len(pos), "triangles": len(arrays["indices"]),
                       "bounds": [pos.min(0).tolist(), pos.max(0).tolist()]}}
    if modify:
        modify(doc)
    encoded = json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False).encode("utf8")
    return reference_file(body=body, version=(1, minor), encoded=encoded)


class WireAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "vector.mten"

    def test_legacy_golden_bytes(self):
        arrays = {"positions": np.frombuffer(POINT_DATA, "<f4").reshape(-1, 3),
                  "indices": np.frombuffer(INDEX_DATA, "<u4").reshape(-1, 3)}
        codec.write(self.path, arrays, {"name": "△"})
        self.assertEqual(self.path.read_bytes(), reference_file())
        # Real 0.1.0 compact output, not a regeneration by the code under test.
        legacy = Path(__file__).resolve().parents[1] / "examples" / "relay.mten"
        self.assertEqual(hashlib.sha256(legacy.read_bytes()).hexdigest(),
                         "d24249d41afd640a8f08d46dce6ba9b23b7657c06ba152c014e36c940f6083fd")
        self.assertEqual(HEADER.unpack_from(legacy.read_bytes())[:3], (b"MTEN", 1, 0))
        old, meta = codec.read(legacy, mmap=False)
        self.assertEqual((len(old["positions"]), len(old["indices"])), (2038, 3252))
        self.assertFalse(codec.is_scene(meta))
        self.assertEqual(len(meta["parts"]), 18)
        digest = hashlib.sha256()
        for name in ("positions", "indices", "normals", "colors"):
            a = old[name]
            digest.update(f"{name}:{a.dtype.str}:{a.shape}:".encode("ascii"))
            digest.update(a.tobytes())
        self.assertEqual(digest.hexdigest(), meta["recipe_mesh_sha256"])

    def test_noncanonical_but_valid_directory(self):
        a, m = two_meshes()
        self.path.write_bytes(wire(a, m))
        codec.validate(self.path)
        b, metadata = codec.read(self.path, mmap=False)
        self.assertTrue(codec.is_scene(metadata))
        self.assertEqual(metadata, m)
        self.assertEqual(set(a), set(b))
        for name, value in a.items():
            self.assertEqual((value.dtype, value.shape, value.tobytes()),
                             (b[name].dtype, b[name].shape, b[name].tobytes()))
        for mode in ("none", "zlib"):
            codec.write(self.path, a, m, compression=mode)
            header = HEADER.unpack_from(self.path.read_bytes())
            self.assertEqual(header[:3], (b"MTEN", 1, 1))
            self.assertEqual(header[-2] % 64, 0)
            manifest = codec.inspect(self.path)
            for entry in manifest["arrays"].values():
                self.assertEqual(entry["offset"] % 64, 0)
            self.assertEqual(manifest["summary"]["bounds"], [[0, 0, 0], [2, 1, 2]])

    def test_legacy_custom_name_is_not_a_scene_marker(self):
        a, _ = two_meshes()
        del a["instance_transforms"]
        # Old applications were allowed to use these names for unrelated data.
        meta = {"scene": {"label": "legacy custom annotation"}}
        self.path.write_bytes(wire(a, meta, minor=0))
        codec.validate(self.path)
        loaded, restored = codec.read(self.path, mmap=False)
        self.assertEqual(restored, meta)
        self.assertFalse(codec.is_scene(restored))
        self.assertEqual(loaded["instance_mesh_ids"].tobytes(), a["instance_mesh_ids"].tobytes())

    def test_version_and_profile_agree(self):
        a, m = two_meshes()
        for minor, meta in [(0, m), (1, {}), (2, m)]:
            with self.subTest(minor=minor):
                self.path.write_bytes(wire(a, meta, minor=minor))
                with self.assertRaises(codec.MeshTensorError):
                    codec.validate(self.path)

    def test_exact_selected_and_total_budgets(self):
        a, m = two_meshes()
        n = a["positions"].nbytes + a["indices"].nbytes
        total = sum(v.nbytes for v in a.values())
        for mode in ("none", "zlib"):
            with self.subTest(mode=mode):
                codec.write(self.path, a, m, compression=mode)
                wanted = ["positions", "indices"]
                read, _ = codec.read(self.path, fields=wanted, mmap=False, max_bytes=n)
                self.assertEqual(set(read), set(wanted))
                codec.validate(self.path, max_bytes=total)
                for mapped in (True, False):
                    with self.assertRaises(ValueError):
                        codec.read(self.path, fields=wanted, mmap=mapped, max_bytes=n - 1)
                with self.assertRaises(ValueError):
                    codec.validate(self.path, max_bytes=total - 1)

    def test_reject_header_layout_mismatch(self):
        a, m = two_meshes()
        good = wire(a, m)
        h = list(HEADER.unpack_from(good))
        for slot, value in ((3, 0), (3, (1 << 20) + 1), (5, h[5] - 1), (6, len(good) + 1)):
            with self.subTest(header_slot=slot, value=value):
                head = list(h)
                head[slot] = value
                self.path.write_bytes(HEADER.pack(*head) + good[HEADER.size:])
                with self.assertRaises(codec.MeshTensorError):
                    codec.inspect(self.path)
        for field, value in (("offset", 1), ("shape", [3, 4, 3]), ("dtype", "<i4")):
            with self.subTest(field=field):
                def change(doc):
                    doc["arrays"]["instance_transforms"][field] = value
                self.path.write_bytes(wire(a, m, modify=change))
                with self.assertRaises(codec.MeshTensorError):
                    codec.validate(self.path)

    def test_reject_invalid_scene_even_with_fresh_checksums(self):
        def cases(a, m):
            for key, row in (("instance_mesh_ids", [1, 2, 0]),
                             ("indices", [[0, 1, 3], [3, 4, 5]])):
                yield key, dict(a, **{key: np.array(row, dtype="<u4")}), m
            for name, row in (("singular", [0, 0, 0, 2]),
                              ("nonfinite", [0, np.inf, 0, 2])):
                t = a["instance_transforms"].copy()
                t[1, 1] = row
                yield name, dict(a, instance_transforms=t), m
            yield "different lengths", dict(a, instance_mesh_ids=a["instance_mesh_ids"][:-1]), m
            for key, value in (("id", "slope"), ("vertex_start", 2),
                               ("face_count", 0), ("face_start", 0)):
                meta = deepcopy(m)
                meta["scene"]["meshes"][1][key] = value
                yield key, a, meta

        for name, arrays, metadata in cases(*two_meshes()):
            with self.subTest(name=name):
                self.path.write_bytes(wire(arrays, metadata))
                with self.assertRaises(codec.MeshTensorError):
                    codec.validate(self.path)
                with self.assertRaises(codec.MeshTensorError):
                    codec.write(self.path, arrays, metadata)


if __name__ == "__main__":
    unittest.main()
