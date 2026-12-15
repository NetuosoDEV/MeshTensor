"""ML regression tests for instancing, allocation bounds, and NumPy/Torch I/O."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from meshtensor import codec, ml


ATTRS = ("normals", "tangents", "uv", "category")


def fixture():
    # Two different local mesh sizes. Mesh B is deliberately FIRST in the
    # instance sequence, so its first indices must be rebased down, not up.
    p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 0], [1, 0, 1], [0, 1, 1]], "f4")
    n = np.array([[0, 0, 1]] * 4 + [[-1, -1, 1]] * 3, "f4")
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t = np.array([[1, 0, 0, 1]] * 4 + [[1, 0, 1, -1]] * 3, "f4")
    t[:, :3] /= np.linalg.norm(t[:, :3], axis=1, keepdims=True)
    tr = np.array([
        [[-2, .25, 0, 2], [0, 3, -.5, 3], [0, 0, .5, 8]],
        [[0, 1, 0, 7], [-1, 0, 0, 3], [0, 0, 2, 4]],
        [[1, 0, 0, 2], [0, 1, 0, 3], [0, 1, 1, 5]],
        [[1, 0, 1, 0], [0, 1, 1, 0], [0, 0, -1, 0]],
    ], "f4")
    arrays = {
        "positions": p, "normals": n, "tangents": t, "uv": p[:, :2].copy(),
        "indices": np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]], "u4"),
        "category": np.arange(7, dtype="i2"),
        "instance_mesh_ids": np.array([1, 0, 1, 0], "u4"),
        "instance_transforms": tr,
    }
    spans = [
        dict(id="plate", vertex_start=0, vertex_count=4, face_start=0, face_count=2),
        dict(id="ramp", vertex_start=4, vertex_count=3, face_start=2, face_count=1),
    ]
    return arrays, {"scene": {"schema": codec.SCENE_SCHEMA, "meshes": spans},
                    "units": "m", "up_axis": "Y"}


def nbytes(batch):
    return sum(a.nbytes for a in batch.values() if isinstance(a, np.ndarray))


class SceneMLTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name) / "scene.mten"
        self.a, self.m = fixture()

    def test_packed_unique_raw_fields_are_mapped_but_not_world_geometry(self):
        codec.write(self.path, self.a, self.m)
        with mock.patch.object(codec, "read", side_effect=AssertionError):
            summary = ml.inspect_summary(self.path)
        self.assertEqual((summary["vertices"], summary["triangles"]), (7, 3))
        self.assertEqual((summary["unique_meshes"], summary["instances"]), (2, 4))
        self.assertEqual(summary["bounds_space"], "mesh_local")
        self.assertEqual(summary["metadata"]["mesh_ids"], ["plate", "ramp"])
        self.assertEqual(summary["bounds"], [[0, 0, 0], [1, 1, 1]])
        with mock.patch.object(codec, "_column", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "scene"):
                ml.load_mesh(self.path)
        data = ml.load_scene(self.path, attributes=ATTRS)
        self.assertIs(data["flattened"], False)
        self.assertEqual(data["mesh_ids"], ("plate", "ramp"))
        np.testing.assert_array_equal(data["vertex_ptr"], [0, 4, 7])
        np.testing.assert_array_equal(data["face_ptr"], [0, 2, 3])
        for key in self.a:
            arr = data[key]
            self.assertIsInstance(arr, np.memmap)
            self.assertFalse(arr.flags.writeable)
            np.testing.assert_array_equal(arr, self.a[key])
        self.assertEqual(data["indices"].dtype, np.uint32)
        owned = ml.load_scene(self.path, mmap=False)
        self.assertTrue(owned["positions"].flags.writeable)
        self.assertNotIn("normals", owned)
        for source in (data, self.a):
            with self.assertRaisesRegex(ValueError, "flatten=True"):
                ml.sample_surface(source, 10)
            with self.assertRaisesRegex(ValueError, "flatten=True"):
                ml.pack_batch([source])
            with self.assertRaisesRegex(ValueError, "flatten=True"):
                ml.reframe(source)

    def test_world_geometry_matches_independent_inverse_transpose(self):
        snapshot = {k: v.copy() for k, v in self.a.items()}
        codec.write(self.path, self.a, self.m, compression="zlib")
        data = ml.load_scene(self.path, flatten=True, attributes=ATTRS)
        self.assertIs(data["flattened"], True)
        self.assertEqual(data["indices"].dtype, np.int64)
        np.testing.assert_array_equal(data["vertex_ptr"], [0, 3, 7, 10, 14])
        np.testing.assert_array_equal(data["face_ptr"], [0, 1, 3, 4, 6])
        np.testing.assert_array_equal(data["indices"], [
            [0, 2, 1], [3, 4, 5], [3, 5, 6], [7, 8, 9], [10, 12, 11], [10, 13, 12]])
        for i, ordinal in enumerate(self.a["instance_mesh_ids"]):
            src = slice(4, 7) if ordinal else slice(0, 4)
            dst = slice(*data["vertex_ptr"][i:i + 2])
            t = self.a["instance_transforms"][i].astype("f8")
            b = t[:, :3]
            points = self.a["positions"][src] @ b.T + t[:, 3]
            normal = self.a["normals"][src] @ np.linalg.inv(b)
            tangent = self.a["tangents"][src, :3] @ b.T
            for v in (normal, tangent):
                v /= np.linalg.norm(v, axis=1, keepdims=True)
            w = self.a["tangents"][src, 3] * np.sign(np.linalg.det(b))
            np.testing.assert_allclose(data["positions"][dst], points, atol=1e-6)
            np.testing.assert_allclose(data["normals"][dst], normal, atol=1e-6)
            np.testing.assert_allclose(data["tangents"][dst, :3], tangent, atol=1e-6)
            np.testing.assert_array_equal(data["tangents"][dst, 3], w)
            for key in ("uv", "category"):
                np.testing.assert_array_equal(data[key][dst], self.a[key][src])
        direct = ml.flatten_scene(self.a, self.m, attributes=ATTRS)
        for k in self.a:
            np.testing.assert_array_equal(direct[k], data[k])
            np.testing.assert_array_equal(snapshot[k], self.a[k])

    def test_world_sampling_semantics_and_frame_provenance(self):
        flat = ml.flatten_scene(self.a, self.m, attributes=ATTRS)
        xyz, face, weights = ml.sample_surface(flat, 8192, seed=21, return_info=True)
        instance, mesh = ml.instance_targets(flat, face)
        np.testing.assert_array_equal(instance, np.array([0, 1, 1, 2, 3, 3])[face])
        np.testing.assert_array_equal(mesh, np.array([1, 0, 0, 1, 0, 0])[face])
        self.assertEqual((instance.dtype, mesh.dtype), (np.int64, np.int64))
        self.assertEqual(set(instance), set(range(4)))
        np.testing.assert_allclose(
            xyz, (flat["positions"][flat["indices"][face]] * weights[..., None]).sum(1),
            atol=1e-6)
        changed = ml.reframe(flat, axes=(-3, 2, -1), scale=2)
        t = self.a["instance_transforms"][:, [2, 1, 0]].copy()
        t *= np.array([-2, 2, -2], "f4")[None, :, None]
        ref = ml.flatten_scene(dict(self.a, instance_transforms=t), self.m, attributes=ATTRS)
        for k in self.a:
            np.testing.assert_allclose(changed[k], ref[k], atol=1e-6)
        for bad in ([-1], [6], [0.5], [True], [[0]]):
            with self.assertRaises(ValueError):
                ml.instance_targets(flat, bad)
        with self.assertRaises(ValueError):
            ml.instance_targets(dict(flat, flattened=False), face)
        with self.assertRaises(ValueError):
            ml.instance_targets(dict(flat, face_ptr=np.array([0, 6])), face)

    def test_binding_ids_are_retained_and_checked(self):
        self.a["instance_binding_ids"] = np.array([2, 0, 1, 0], "u4")
        self.m["glb_scene"] = {"bindings": [{"mesh": 0}, {"mesh": 1}, {"mesh": 1}]}
        codec.write(self.path, self.a, self.m)
        self.assertEqual(ml.inspect_summary(self.path)["metadata"]["glb_scene"]["bindings"], 3)
        for flatten in (False, True):
            data = ml.load_scene(self.path, flatten=flatten)
            np.testing.assert_array_equal(data["instance_binding_ids"], [2, 0, 1, 0])
        self.a["instance_binding_ids"][0] = 0  # binding 0 is not for mesh 1
        with self.assertRaises(ValueError):
            ml.flatten_scene(self.a, self.m)

    def test_grouped_path_matches_generic_across_instance_and_block_boundaries(self):
        # Force same-mesh runs including alternating positive / negative
        # determinants, then force splitting a single instance's rows.
        self.a["instance_mesh_ids"][:] = [1, 1, 0, 0]
        ref = ml.flatten_scene(self.a, self.m, attributes="uv")
        for block in (16_384, 2):
            with mock.patch.object(ml, "_EXPAND_BLOCK", block), mock.patch.object(
                    ml, "_BLOCK", 1 if block == 2 else 65_536):
                flat = ml.flatten_scene(self.a, self.m)
            for key in ("positions", "indices", "vertex_ptr", "face_ptr"):
                np.testing.assert_array_equal(flat[key], ref[key])

    def test_documented_scene_summary_and_reserved_names(self):
        self.m["scene_recipe"] = {"library": "not published"}
        self.m["glb_scene"] = {"materials": 5}
        codec.write(self.path, self.a, self.m)
        summary = ml.inspect_summary(self.path)
        self.assertTrue(summary["metadata"]["has_recipe"])
        self.assertEqual(summary["metadata"]["glb_scene"]["materials"], 5)
        self.assertNotIn("scene_recipe", summary["metadata"])
        with mock.patch.object(ml, "_SUMMARY_BYTES", 360):
            clipped = ml.inspect_summary(self.path)
        self.assertTrue(clipped["truncated"])
        self.assertIn("positions", clipped["arrays"])
        self.assertIn("indices", clipped["arrays"])

    def test_preflight_budget_and_amplification(self):
        codec.write(self.path, self.a, self.m)
        for flatten in (False, True):
            b = ml.load_scene(self.path, flatten=flatten, attributes=ATTRS)
            size = nbytes(b)
            ml.load_scene(self.path, flatten=flatten, attributes=ATTRS, max_bytes=size)
            with self.assertRaisesRegex(ValueError, "max_bytes"):
                ml.load_scene(self.path, flatten=flatten, attributes=ATTRS, max_bytes=size - 1)
        with self.assertRaisesRegex(ValueError, "max_bytes"):
            ml.flatten_scene(self.a, self.m, max_bytes=1)
        # Just 1.1 MiB of custom features, but >1 GiB after instancing.
        a = dict(self.a, category=np.zeros((7, 160_000), "u1"),
                 instance_mesh_ids=np.zeros(2000, "u4"),
                 instance_transforms=np.tile(np.eye(3, 4, dtype="f4"), (2000, 1, 1)))
        with mock.patch.object(ml, "_expand", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "max_bytes"):
                ml.flatten_scene(a, self.m, attributes="category")

    def test_scene_reference_integrity_even_with_crc_disabled(self):
        codec.write(self.path, self.a, self.m)
        raw = ml.load_scene(self.path)
        offset = raw["instance_mesh_ids"].offset
        del raw
        with self.path.open("r+b") as f:
            f.seek(offset)
            f.write(b"\xff" * 4)
        for flatten in (True, False):
            with mock.patch.object(np, "bincount", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "unknown mesh"):
                    ml.load_scene(self.path, verify=False, flatten=flatten)

    def test_bad_options_and_rejected_attributes(self):
        codec.write(self.path, self.a, self.m)
        for args in (dict(flatten=1), dict(backend="cuda"), dict(max_bytes=False),
                     dict(max_bytes=None), dict(max_bytes=-1), dict(attributes="mesh_ids"),
                     dict(attributes=("instance_mesh_ids",)), dict(attributes=("",))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ml.load_scene(self.path, **args)
        for a in (dict(self.a, tangents=self.a["tangents"][:, :3]),
                  dict(self.a, tangents=self.a["tangents"] * 0),
                  dict(self.a, tangents=self.a["tangents"].astype("f8"))):
            with self.assertRaisesRegex(ValueError, "tangents"):
                ml.flatten_scene(a, self.m, attributes="tangents")
        with self.assertRaisesRegex(ValueError, "per-vertex"):
            ml.flatten_scene(dict(self.a, custom=np.zeros(3)), self.m, attributes="custom")
        with self.assertRaisesRegex(ValueError, "missing"):
            ml.flatten_scene(self.a, self.m, attributes="missing")
        with self.assertRaisesRegex(ValueError, "NumPy"):
            ml.flatten_scene(dict(self.a, indices=[[0, 1, 2]]), self.m)

    def test_big_endian_strides_zero_normals_and_extreme_transforms(self):
        baseline = ml.flatten_scene(self.a, self.m, attributes=ATTRS)
        swapped = {k: v.astype(v.dtype.newbyteorder(">")) for k, v in self.a.items()}
        swapped["category"] = self.a["category"][::-1]
        actual = ml.flatten_scene(swapped, self.m, attributes=ATTRS)
        for key in ("positions", "normals", "tangents", "indices"):
            np.testing.assert_array_equal(actual[key], baseline[key])
        self.a["normals"][:] = 0
        np.testing.assert_array_equal(ml.flatten_scene(
            self.a, self.m, attributes="normals")["normals"], 0)
        # Cancellation in a naive three-factor determinant loses its sign.
        mat = np.eye(3, dtype="f4") + np.array([5e6, 5e6, -1e7], "f4")
        self.a["instance_transforms"][0, :, :3] = mat
        self.a["instance_transforms"][1, :, :3] = mat[:, [0, 2, 1]]
        flat = ml.flatten_scene(self.a, self.m)
        np.testing.assert_array_equal(flat["indices"][:2], [[0, 1, 2], [3, 5, 4]])
        with self.assertRaisesRegex(ValueError, "orientation"):
            ml.reframe(flat, scale=1.3)  # rounding reverses a near-singular matrix
        self.a["positions"][0, 0] = np.finfo("f4").max
        for attrs in ((), ("normals",)):
            with self.assertRaisesRegex(ValueError, "float32 range"):
                ml.flatten_scene(self.a, self.m, attributes=attrs)

    def test_bounds_on_reframed_origin_and_provenance(self):
        self.a["positions"][:] = 0
        self.a["instance_transforms"][0, 0, 0] = np.finfo("f4").max
        flat = ml.flatten_scene(self.a, self.m)
        with self.assertRaisesRegex(ValueError, "rescaled transforms"):
            ml.reframe(flat, scale=2.0)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ml._unit(np.array([[np.inf, 0., 0.]]))

    def test_block_boundaries_and_one_wide_row(self):
        self.a["category"] = np.arange(7, dtype="u1")[:, None] * np.ones((1, 550_000), "u1")
        flat = ml.flatten_scene(self.a, self.m, attributes="category")
        np.testing.assert_array_equal(flat["category"][:, -1], [4,5,6,0,1,2,3]*2)
        k = 65_537
        self.a["instance_mesh_ids"] = np.arange(k, dtype="u4") % 2
        t = self.a["instance_transforms"] = np.tile(np.eye(3, 4, dtype="f4"), (k, 1, 1))
        t[:, 0, 3] = np.arange(k)
        flat = ml.flatten_scene(self.a, self.m, attributes="normals")
        np.testing.assert_array_equal(flat["positions"][flat["vertex_ptr"][:-1], 0],
                                      np.arange(k))
        np.testing.assert_array_equal(flat["indices"][flat["face_ptr"][:-1], 0],
                                      flat["vertex_ptr"][:-1])

    def test_legacy_static_as_one_identity_instance(self):
        a = {k: self.a[k] for k in ("positions", "indices", "normals")}
        codec.write(self.path, a, {"name": "static", "scene": {"note": "not a profile"}})
        raw = ml.load_mesh(self.path)
        self.assertEqual(set(raw), {"positions", "indices"})
        self.assertIsInstance(raw["positions"], np.memmap)
        self.assertNotIn("instances", ml.inspect_summary(self.path))
        for flattened in (False, True):
            loaded = ml.load_scene(self.path, flatten=flattened, attributes="normals")
            self.assertEqual(loaded["mesh_ids"], ("static",))
            self.assertEqual(loaded["indices"].dtype, np.int64 if flattened else np.uint32)
            np.testing.assert_array_equal(loaded["positions"], a["positions"])
            np.testing.assert_array_equal(loaded["instance_transforms"], np.eye(3, 4)[None])
            np.testing.assert_array_equal(loaded["instance_mesh_ids"], [0])

    def test_torch_preparation_handles_singleton_strides(self):
        buf = np.arange(10, dtype="f4")
        invalid = np.ndarray((1, 3), dtype="f4", buffer=buf, strides=(1, 4))
        self.assertTrue(invalid.flags.c_contiguous and invalid.flags.aligned)
        prepared = ml._torch_array("positions", invalid, False)
        self.assertFalse(np.shares_memory(prepared, buf))
        self.assertTrue(all(s % 4 == 0 for s in prepared.strides))
        unaligned = np.ndarray((2, 3), dtype="f4", buffer=bytearray(25), offset=1)
        for a in (unaligned, np.asfortranarray(self.a["positions"]), buf[::-2]):
            self.assertFalse(np.shares_memory(ml._torch_array("x", a, False), a))
        with self.assertRaisesRegex(ValueError, "numeric"):
            ml._torch_array("s", ["string"], False)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch is not installed")
    def test_cpu_torch_scene_copy_dtype_indexing_and_limit(self):
        import torch
        codec.write(self.path, self.a, self.m)
        for flatten in (False, True):
            tensors = ml.load_scene(self.path, flatten=flatten, backend="torch", attributes=ATTRS)
            self.assertIs(tensors["flattened"], flatten)
            self.assertEqual(tensors["mesh_ids"], ("plate", "ramp"))
            self.assertEqual(tensors["indices"].dtype, torch.long)
            self.assertEqual(tensors["instance_mesh_ids"].dtype, torch.long)
            self.assertEqual(tensors["category"].dtype, torch.int16)
            self.assertEqual(tensors["positions"].device.type, "cpu")
            tri = tensors["positions"][tensors["indices"]]
            self.assertEqual(tuple(tri.shape), (6 if flatten else 3, 3, 3))
            tensors["positions"][0, 0] = 42
            tensors["instance_transforms"][0, 0, 0] = 42
            pristine = ml.load_scene(self.path, flatten=flatten)
            self.assertNotEqual(pristine["positions"][0, 0], 42)
            self.assertNotEqual(pristine["instance_transforms"][0, 0, 0], 42)
            budget = sum(a.numel() * a.element_size() for a in tensors.values()
                         if isinstance(a, torch.Tensor))
            with self.assertRaisesRegex(ValueError, "max_bytes"):
                ml.load_scene(self.path, flatten=flatten, backend="torch",
                              attributes=ATTRS, max_bytes=budget - 1)
        x = np.ndarray((1, 3), dtype="f4", buffer=np.arange(3, dtype="f4"), strides=(1, 4))
        np.testing.assert_array_equal(ml.to_torch({"x": x})["x"].numpy(), x)


if __name__ == "__main__":
    unittest.main()
