"""Scene codec regressions: no geometry expansion, bounded I/O and affine signs."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from meshtensor import codec


def scene(k=317):
    poses = np.tile(np.eye(4, dtype="<f4")[:3], (k, 1, 1))
    poses[:, 0, 3] = np.arange(k) + 10
    poses[::3, 2, 2] = -2
    arrays = {
        "positions": np.tile(np.eye(3, dtype="<f4"), (2, 1)),
        "indices": np.arange(6, dtype="<u4").reshape(2, 3),
        "instance_mesh_ids": np.arange(k, dtype="<u4") % 2,
        "instance_transforms": poses,
        "instance_binding_ids": np.zeros(k, dtype="<u4"),
    }
    meshes = [dict(id=name, vertex_start=i * 3, vertex_count=3, face_start=i, face_count=1)
              for i, name in enumerate(("деталь", "部品"))]
    return arrays, {"scene": {"schema": "mten.scene/1", "meshes": meshes}}


class SceneCodecTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scene.mten"

    def test_shared_geometry_raw_mapping_and_compact_repack(self):
        source, meta = scene()
        codec.validate_scene(source, meta)
        for mode in ("none", "zlib"):
            codec.write(self.path, source, meta, compression=mode)
            first = self.path.read_bytes()
            self.assertEqual(first[:8], b"MTEN\x01\x00\x01\x00")
            codec.write(self.path, dict(reversed(list(source.items()))), meta, compression=mode)
            self.assertEqual(first, self.path.read_bytes())
            doc = codec.inspect(self.path)
            self.assertEqual(doc["summary"], {"vertices": 6, "triangles": 2,
                                              "bounds": [[0.] * 3, [1.] * 3]})
            arrays, actual = codec.read(self.path, scene=True)
            self.assertEqual(actual, meta)
            self.assertEqual(set(arrays), set(source))
            for key in source:
                self.assertEqual(arrays[key].tobytes(), source[key].tobytes())
                if mode == "none":
                    self.assertIsInstance(arrays[key], np.memmap)
                    self.assertFalse(arrays[key].flags.writeable)
                    self.assertEqual(arrays[key].ctypes.data % 64, 0)
                    self.assertEqual(arrays[key].offset % 64, 0)
            if mode == "zlib":
                for key in ("instance_mesh_ids", "instance_transforms"):
                    self.assertEqual(doc["arrays"][key]["codec"], "zlib-shuffle")
            del arrays

    def test_orientation_exact_zero_cancellation_and_reflection(self):
        arrays, meta = scene(8193)
        t = arrays["instance_transforms"]
        # det(I + u v^T) = 1 + v^T u = 1 exactly with u=[1,1,1].
        # A direct floating point sum of six determinant terms returns zero.
        a = np.eye(3, dtype="f4") + np.array([5_000_000, 5_000_000, -10_000_000], "f4")
        t[0, :, :3], t[1, :, :3] = a, a[:, ::-1]
        t[2, :, :3] = np.eye(3, dtype="f4") * np.finfo("f4").smallest_subnormal
        t[3, :, :3] = np.eye(3, dtype="f4") * np.finfo("f4").max
        for poses in (t, t.astype(">f4"), np.asfortranarray(t)):
            signs = codec.transform_signs(poses)
            self.assertEqual(signs.dtype, np.int8)
            self.assertEqual(signs[:4].tolist(), [1, -1, 1, 1])
        codec.validate_scene(arrays, meta)
        # First row of the next internal block, with dependent linear rows.
        t[-1, 2, :3] = t[-1, 0, :3] + t[-1, 1, :3]
        with self.assertRaisesRegex(codec.MeshTensorError, r"\[8192\].*singular"):
            codec.transform_signs(t)
        with self.assertRaises(codec.MeshTensorError):
            codec.validate_scene(arrays, meta)
        for bad in (t.astype("f8"), t[:0], t[:, :, :3], t[:1].tolist()):
            with self.assertRaises(codec.MeshTensorError):
                codec.transform_signs(bad)

    def test_profile_and_memory_budget_fail_before_touching_columns(self):
        arrays, meta = scene()
        codec.write(self.path, arrays, meta, compression="zlib")
        with patch.object(codec, "_column", side_effect=AssertionError("payload touched")):
            for kwargs in ({"scene": False}, {"scene": 1}, {"max_bytes": -1},
                           {"max_bytes": True}, {"max_bytes": 1.0},
                           {"max_bytes": arrays["positions"].nbytes - 1,
                            "fields": ["positions"], "mmap": False, "verify": False}):
                with self.subTest(options=kwargs), self.assertRaises(codec.MeshTensorError):
                    codec.read(self.path, **kwargs)
            self.assertEqual(codec.read(self.path, fields=(), scene=True, max_bytes=0), ({}, meta))
        codec.write(self.path, arrays)  # old format: those extra names are opaque
        self.assertEqual(self.path.read_bytes()[:8], b"MTEN\x01\x00\x00\x00")
        with self.assertRaises(codec.MeshTensorError):
            codec.read(self.path, scene=True)
        with self.assertRaises(codec.MeshTensorError):
            codec.validate_scene(arrays, {})

    def test_instance_count_limit_and_shape_preflight(self):
        arrays, meta = scene(1)
        k = codec.MAX_INSTANCES + 1
        over = {"instance_mesh_ids": np.broadcast_to(np.uint32(0), (k,)),
                "instance_transforms": np.broadcast_to(arrays["instance_transforms"], (k, 3, 4))}
        bad = [{"instance_mesh_ids": np.zeros((1, 1), dtype="u4")},
               {"instance_mesh_ids": np.zeros(1, dtype="i4")},
               {"instance_mesh_ids": np.empty(0, dtype="u4")},
               {"instance_transforms": np.zeros((1, 4, 4), dtype="f4")},
               {"instance_transforms": np.zeros((2, 3, 4), dtype="f4")}, over]
        with patch.object(codec.np, "ascontiguousarray", side_effect=AssertionError("copied")):
            for changes in bad:
                with self.assertRaises(codec.MeshTensorError):
                    codec.write(self.path, {**arrays, **changes}, meta)
        self.assertFalse(self.path.exists())

    def test_scene_ids_counts_and_optional_data(self):
        arrays, meta = scene(3)
        meshes = meta["scene"]["meshes"]
        for bad in (None, "", " ", "a\nb", "a\0", "部品", "я" * 129, 7):
            meshes[0]["id"] = bad
            with self.subTest(bad=bad), self.assertRaises(codec.MeshTensorError):
                codec.validate_scene(arrays, meta)
        meshes[0]["id"] = "я" * 128
        codec.validate_scene(arrays, meta)
        for key, value in (("vertex_count", True), ("face_count", 1.0),
                           ("vertex_start", -1), ("face_start", False)):
            orig = meshes[0][key]
            meshes[0][key] = value
            with self.assertRaises(codec.MeshTensorError):
                codec.validate_scene(arrays, meta)
            meshes[0][key] = orig
        for key in ("instance_mesh_ids", "instance_transforms"):
            with self.assertRaises(codec.MeshTensorError):
                codec.validate_scene({k: a for k, a in arrays.items() if k != key}, meta)
        for invalid in ([], meshes[:1], [meshes[0]] * (codec.MAX_MESHES + 1),
                        [dict(meshes[0], label=1), meshes[1]]):
            meta["scene"]["meshes"] = invalid
            with self.assertRaises(codec.MeshTensorError):
                codec.validate_scene(arrays, meta)

    def test_nonadjacent_selected_column_padding(self):
        arrays, meta = scene(3)
        codec.write(self.path, arrays, meta)
        doc = codec.inspect(self.path)
        blob = bytearray(self.path.read_bytes())
        base = struct.unpack_from("<Q", blob, 16)[0]
        offset = doc["arrays"]["instance_transforms"]["offset"]
        blob[base + offset - 1] = 1
        self.path.write_bytes(blob)
        codec.read(self.path, fields=["positions", "instance_mesh_ids"])
        with self.assertRaisesRegex(codec.MeshTensorError, "nonzero padding"):
            codec.read(self.path, fields=["instance_transforms"])

    def test_manifest_diagnostics_without_payload_reads(self):
        arrays, meta = scene(3)
        arrays["zero"] = np.empty(0, "u1")
        codec.write(self.path, arrays, meta)
        data = self.path.read_bytes()
        prefix = struct.Struct("<4sHHIIQQ")
        _, _, _, size, _, start, _ = prefix.unpack_from(data)
        doc = data[32:32 + size]
        body = data[start:]
        for fragment, error in ((b'"a":1,"a":2,', "duplicate JSON key"),
                                (b'"id":184467440737095516150,', "integer out of range"),
                                (b'"a":"\\ud800",', "Unicode scalar"),
                                (b'"a":"\xff",', "UTF-8 JSON manifest"),
                                (b'"a":null,,', "UTF-8 JSON manifest"),
                                (None, "empty tensor")):
            if fragment is None:
                raw = doc.replace(b'"zero":{"codec":"raw","crc32":0',
                                  b'"zero":{"codec":"raw","crc32":1')
            else:
                raw = doc.replace(b'"metadata":{', b'"metadata":{' + fragment)
            first = (32 + len(raw) + 63) & ~63
            header = prefix.pack(b"MTEN", 1, 1, len(raw), zlib.crc32(raw),
                                 first, first + len(body))
            self.path.write_bytes((header + raw).ljust(first, b"\0") + body)
            with self.subTest(error=error), self.assertRaisesRegex(codec.MeshTensorError, error):
                codec.inspect(self.path)


if __name__ == "__main__":
    unittest.main()
