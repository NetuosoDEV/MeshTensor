"""ML contract tests. Optional PyTorch is not required for the NumPy suite."""
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from meshtensor import codec, ml, recipe


def triangle():
    return {
        "positions": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="f4"),
        "indices": np.array([[0, 1, 2]], dtype="u4"),
        "normals": np.array([[0, 0, 1]] * 3, dtype="f4"),
        "labels": np.array([17, 23, 71], dtype="u2"),
    }


class MLInputTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name) / "sample.mten"

    def test_header_projection_is_not_raw_data(self):
        arrays = triangle()
        meta = {"name": "Угол", "labels": ["sharp", "corner"], "units": "cm",
                "up_axis": "Z", "recipe": {"hidden": "not in output"},
                "glb": {"primitives": [{}, {}], "omitted": ["textures"]},
                "extra": [3] * 4000}
        codec.write(self.path, arrays, meta)
        with mock.patch.object(codec, "read", side_effect=AssertionError):
            record = ml.inspect_summary(self.path)
        self.assertEqual(record["metadata"], {
            "name": "Угол", "labels": ["sharp", "corner"], "units": "cm",
            "up_axis": "Z", "has_recipe": True,
            "glb": {"primitives": 2, "omitted": ["textures"]}})
        self.assertEqual(record["vertices"], 3)
        self.assertEqual(record["triangles"], 1)
        self.assertEqual(record["bounds"], [[0, 0, 0], [1, 1, 0]])
        self.assertEqual(record["arrays"]["indices"], {"dtype": "<u4", "shape": [1, 3]})
        self.assertFalse(record["truncated"])

    def test_bounded_text_even_for_escaped_unicode(self):
        arrays = triangle()
        for i in range(33):
            arrays[f"attr_{i:02}" + ("x" * 56)] = np.ones((2, 3), dtype="f4")
        text = "\x01🎨" * 600
        meta = {"name": text, "description": text, "labels": [text] * 12,
                "parts": [{"id": text} for _ in range(30)],
                "glb": {"omitted": [text] * 11}}
        codec.write(self.path, arrays, meta)
        record = ml.inspect_summary(self.path)
        compact = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
        self.assertLessEqual(len(compact), 4096)
        self.assertTrue(record["truncated"])
        self.assertEqual(record["metadata"]["part_count"], 30)
        self.assertEqual(record["array_count"], len(arrays))
        self.assertIn("positions", record["arrays"])
        self.assertIn("indices", record["arrays"])
        self.assertNotIn("units", record["metadata"])

    def test_lazy_verified_selection(self):
        arrays = triangle()
        arrays["zz_extra"] = np.arange(32, dtype="i4")
        codec.write(self.path, arrays)
        with self.path.open("r+b") as out:
            out.seek(-1, 2)  # Last byte of zz_extra, not geometry
            out.write(b"\xff")
        self.assertEqual(ml.inspect_summary(self.path)["triangles"], 1)
        mesh = ml.load_mesh(self.path, attributes="labels")
        self.assertEqual(set(mesh), {"positions", "indices", "labels"})
        self.assertIsInstance(mesh["positions"], np.memmap)
        self.assertFalse(mesh["positions"].flags.writeable)
        np.testing.assert_array_equal(mesh["labels"], arrays["labels"])
        self.assertTrue(ml.load_mesh(self.path, mmap=False)["positions"].flags.writeable)
        for attrs in (["zz_extra"], ["missing"], ["labels", "labels"], ["indices"]):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                ml.load_mesh(self.path, attributes=attrs)

    def test_compressed_recipe_roundtrip_to_supervised_points(self):
        mesh, meta = recipe.compile_recipe({
            "schema": recipe.SCHEMA, "name": "two parts",
            "parts": [{"id": "left", "shape": "box", "size": [1, 1, 1]},
                      {"id": "right", "shape": "box", "size": [1, 1, 1],
                       "at": [4, 0, 0]}]})
        codec.write(self.path, mesh, meta, compression="zlib")
        summary = ml.inspect_summary(self.path)
        self.assertEqual(summary["metadata"]["part_ids"], ["left", "right"])
        actual = ml.load_mesh(self.path, attributes=["colors"])
        np.testing.assert_array_equal(actual["colors"], mesh["colors"])
        points, face_ids, _ = ml.sample_surface(actual, 1000, seed=42, return_info=True)
        targets, names = ml.part_targets(codec.inspect(self.path)["metadata"], face_ids,
                                         triangle_count=summary["triangles"])
        self.assertEqual(names, ("left", "right"))
        self.assertEqual(targets.dtype, np.int64)
        np.testing.assert_array_equal(targets, (points[:, 0] > 2).astype(np.int64))
        self.assertEqual(len(np.unique(targets)), 2)

    def test_rejects_invalid_parts(self):
        p = {"id": "first", "face_start": 0, "face_count": 1}
        q = {"id": "last", "face_start": 1, "face_count": 1}
        for parts in (None, [], [p], [q, p], [p, p], [p, dict(q, id="first")],
                      [p, dict(q, face_start=2)], [p, dict(q, face_count=False)],
                      [p, dict(q, face_count=2)], [p, dict(q, id="")], [p, "q"]):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                ml.part_targets({"parts": parts}, [0, 1], triangle_count=2)
        for ids in ([0, -1], [0, 2], [0.5], [[1]], [True]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                ml.part_targets({"parts": [p, q]}, ids, triangle_count=2)
        ids, names = ml.part_targets({"parts": [p, q]}, [1, 0, 0, 1], triangle_count=2)
        self.assertEqual(names, ("first", "last"))
        np.testing.assert_array_equal(ids, [1, 0, 0, 1])
        for bad in (True, 0, -1, 2**63):
            with self.assertRaises(ValueError):
                ml.part_targets({"parts": [p, q]}, [0], triangle_count=bad)


class MLGeometryTests(unittest.TestCase):
    def test_offsets_rebase_no_padding_or_mutation(self):
        a = triangle()
        empty = {"positions": np.zeros((1, 3), "f4"), "indices": np.empty((0, 3), "u4"),
                 "labels": np.array([41], dtype="u2")}
        data = ml.pack_batch((m for m in (a, empty, a)), attributes=["labels"])
        self.assertEqual(data["positions"].shape, (7, 3))
        self.assertEqual(data["positions"].dtype, np.float32)
        np.testing.assert_array_equal(data["indices"], [[0, 1, 2], [4, 5, 6]])
        np.testing.assert_array_equal(data["vertex_ptr"], [0, 3, 4, 7])
        np.testing.assert_array_equal(data["face_ptr"], [0, 1, 1, 2])
        for key in ("indices", "vertex_ptr", "face_ptr"):
            self.assertEqual(data[key].dtype, np.int64)
        self.assertEqual(data["labels"].dtype, np.uint16)
        np.testing.assert_array_equal(data["labels"], [17, 23, 71, 41, 17, 23, 71])
        np.testing.assert_array_equal(a["indices"], [[0, 1, 2]])

    def test_rejects_malformed_batches(self):
        a = triangle()
        with self.assertRaises(ValueError):
            ml.pack_batch([])
        with self.assertRaises(ValueError):
            ml.pack_batch([a], attributes=["face_ptr"])
        for bad in (np.array([[0, -1, 2]]), np.array([[0, 1, 3]]),
                    np.array([[0, 1, 2**64 - 1]], "u8"), np.zeros((1, 3), dtype="f4")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ml.pack_batch([a, dict(a, indices=bad)])
        for bad in (a["labels"][:1], a["labels"].astype(np.int32), a["labels"][:, None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ml.pack_batch([a, dict(a, labels=bad)], attributes="labels")

    def test_normalization_bounds_and_inverse(self):
        p = np.array([[3, 2, 1], [6, 1, -2], [14, -3, 4]], dtype="f4")
        z, xf = ml.normalize_positions(p)
        self.assertEqual(z.dtype, np.float32)
        self.assertAlmostEqual(float(np.abs(z).max()), 1.0)
        np.testing.assert_allclose(xf.restore(z), p, rtol=0, atol=xf.scale * 1e-7)
        only = p[0:1]
        zero, xf = ml.normalize_positions(only)
        np.testing.assert_array_equal(zero, np.zeros_like(only))
        np.testing.assert_array_equal(xf.restore(zero), only)
        extreme = np.array([[-1, 0, 0], [1, 0, 0]], "f4") * np.finfo("f4").max
        z, xf = ml.normalize_positions(extreme)
        np.testing.assert_array_equal(xf.restore(z), extreme)
        with self.assertRaises(ValueError):
            xf.restore(np.zeros(3))
        # Exercise multiple chunks, a short tail and non-contiguous input.
        grid = np.arange(70_001 * 6, dtype="f4").reshape(-1, 6)[::-1, ::2]
        z, xf = ml.normalize_positions(grid)
        expected = ((grid - xf.center) / xf.scale).astype("f4")
        np.testing.assert_array_equal(z, expected)
        np.testing.assert_allclose(xf.restore(z), grid, rtol=0, atol=xf.scale * 1e-7)
        np.testing.assert_array_equal(z, expected)
        for bad in (np.full((1, 3), np.nan, dtype="f4"), p[:0], p.astype(int)):
            with self.assertRaises(ValueError):
                ml.normalize_positions(bad)

    def test_all_48_signed_axis_maps_preserve_normals_and_winding(self):
        a = triangle()
        a["tangents"] = np.array([[1, 0, 0, s] for s in (1, -1, 1)], dtype="f4")
        for perm in itertools.permutations((1, 2, 3)):
            for signs in itertools.product((-1, 1), repeat=3):
                axes = tuple(a * b for a, b in zip(perm, signs))
                inv = tuple(signs[perm.index(k)] * (perm.index(k) + 1) for k in (1, 2, 3))
                with self.subTest(axes=axes):
                    b = ml.reframe(a, axes=axes, scale=100)
                    p, q, r = b["positions"][b["indices"][0]]
                    np.testing.assert_allclose(np.cross(q - p, r - p) / 10000, b["normals"][0])
                    tangents = b["tangents"]
                    bitangents = np.cross(b["normals"], tangents[:, :3]) * tangents[:, 3:]
                    expected = np.eye(3, dtype="f4")[1, np.array(perm) - 1] * signs
                    np.testing.assert_array_equal(bitangents, a["tangents"][:, 3:] * expected)
                    restored = ml.reframe(b, axes=inv, scale=0.01)
                    for field in a:
                        np.testing.assert_array_equal(restored[field], a[field])
        for kwargs in (dict(scale=0), dict(scale=np.nan), dict(axes=(1, 2, -2)),
                       dict(scale=True), dict(axes=(1.0, 2, 3)),
                       dict(axes=(1, True, 3)), dict(scale=1e90)):
            with self.assertRaises(ValueError):
                ml.reframe(a, **kwargs)
        with self.assertRaisesRegex(ValueError, "normals"):
            ml.reframe(dict(a, normals=a["normals"][:2]))
        for t in (np.zeros((3, 4), "f4"), np.zeros((3, 3), "f4"),
                  np.full((3, 4), np.nan, "f4")):
            with self.assertRaisesRegex(ValueError, "tangents"):
                ml.reframe(dict(a, tangents=t))

    def test_masked_arrays_do_not_silently_drop_the_mask(self):
        a = triangle()
        a["labels"] = np.ma.array(a["labels"], mask=[False, True, False])
        with self.assertRaisesRegex(ValueError, "mask"):
            ml.pack_batch([a], attributes="labels")
        with self.assertRaisesRegex(ValueError, "mask"):
            ml._torch_array("labels", a["labels"], False)
        with self.assertRaisesRegex(ValueError, "mask"):
            ml.normalize_positions(np.ma.array(a["positions"], mask=True))

    def test_face_distribution_and_barycentric_transfer(self):
        # Areas 0, 0.5, 1.5, 0. Zero-area faces must never be sampled.
        m = {"positions": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                    [10, 0, 0], [13, 0, 0], [10, 1, 0]], "f4"),
             "indices": np.array([[0, 0, 0], [0, 1, 2], [3, 4, 5], [3, 3, 3]], "u4")}
        pts, ids, weights = ml.sample_surface(m, 70_000, seed=412, return_info=True)
        self.assertEqual(pts.shape, (70000, 3))
        self.assertEqual(pts.dtype, np.float32)
        self.assertEqual(ids.dtype, np.int64)
        self.assertTrue(np.all((ids == 1) | (ids == 2)))
        self.assertLess(abs((ids == 2).mean() - 0.75), 0.01)
        self.assertTrue(np.min(weights) >= 0)
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-15)
        np.testing.assert_allclose(weights.mean(axis=0), 1 / 3, rtol=0, atol=.005)
        decoded = (m["positions"][m["indices"][ids]] * weights[..., None]).sum(axis=1)
        np.testing.assert_allclose(decoded, pts, rtol=1e-6)
        # Both across and within the chunk boundary.
        np.testing.assert_array_equal(pts[:66000], ml.sample_surface(m, 66000, seed=412))

    def test_sampling_edge_cases(self):
        mesh = triangle()
        self.assertEqual(ml.sample_surface(mesh, 0).shape, (0, 3))
        p, ids, w = ml.sample_surface(mesh, 0, return_info=True)
        self.assertEqual((p.shape, ids.shape, w.shape), ((0, 3), (0,), (0, 3)))
        for n in (True, -1, 1.5):
            with self.assertRaises((TypeError, ValueError)):
                ml.sample_surface(mesh, n)
        for faces in (np.zeros((1, 3), dtype="u4"), np.empty((0, 3), dtype="u4")):
            with self.assertRaisesRegex(ValueError, "area"):
                ml.sample_surface(dict(mesh, indices=faces), 1)
        base = ml.sample_surface(mesh, 100, seed=7)
        for dim in (1e-30, 1e30):
            scaled = dict(mesh, positions=mesh["positions"] * np.float32(dim))
            sample = ml.sample_surface(scaled, 100, seed=7)
            np.testing.assert_allclose(sample / np.float32(dim), base, atol=1e-6)

    def test_torch_array_preparation(self):
        a = triangle()
        p = a["positions"]
        self.assertTrue(np.shares_memory(ml._torch_array("positions", p, False), p))
        self.assertFalse(np.shares_memory(ml._torch_array("positions", p, True), p))
        p.flags.writeable = False
        for arr in (p, p[::-1], p.astype(">f4"), p[:1][::-1]):
            result = ml._torch_array("positions", arr, False)
            self.assertTrue(result.flags.c_contiguous and result.flags.writeable)
            self.assertTrue(result.dtype.isnative)
            self.assertFalse(np.shares_memory(result, p))
            np.testing.assert_array_equal(result, arr)
        self.assertEqual(ml._torch_array("indices", a["indices"], False).dtype, np.int64)
        with self.assertRaises(ValueError):
            ml._torch_array("indices", np.array([2**64 - 1], dtype="u8"), False)
        with mock.patch.dict(sys.modules, {"torch": None}), self.assertRaisesRegex(
                ImportError, "PyTorch"):
            ml.to_torch(a)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch is not installed")
    def test_torch_cpu(self):
        import torch
        a = triangle()
        a["positions"].flags.writeable = False
        tensors = ml.to_torch({k: a[k] for k in ("positions", "indices")})
        self.assertEqual(tensors["indices"].dtype, torch.int64)
        self.assertEqual(tensors["positions"].dtype, torch.float32)
        tensors["positions"][0, 0] = 123
        self.assertEqual(a["positions"][0, 0], 0)
        self.assertEqual(tuple(tensors["positions"][tensors["indices"]].shape), (1, 3, 3))
        batch = ml.pack_batch([a, a])
        shared = ml.to_torch(batch)
        isolated = ml.to_torch(batch, copy=True)
        shared["positions"][0, 1] = 77
        self.assertEqual(batch["positions"][0, 1], 77)
        self.assertEqual(isolated["positions"][0, 1].item(), 0)


if __name__ == "__main__":
    unittest.main()
