"""Direct bridge checks for MeshTensor 1.1: no external assets or JS dependencies."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from meshtensor import codec, glb, scene
from tests.test_glb import PIXEL, chunks, glb_bytes, triangle

EXT = "EXT_mesh_gpu_instancing"


def mesh_library(count=3):
    values = triangle()
    values["instance_mesh_ids"] = np.zeros(count, "<u4")
    values["instance_transforms"] = np.tile(np.eye(4, dtype="<f4")[:3], (count, 1, 1))
    values["instance_transforms"][:, 0, 3] = np.arange(count)
    span = dict(id="prototype", vertex_start=0, face_start=0, vertex_count=3, face_count=1)
    return values, {"scene": {"schema": "mten.scene/1", "meshes": [span]},
                    "units": "m", "up_axis": "Y"}


def gpu_input(doc, data, *, size=1):
    """Hand author TRS accessors, including normalized signed byte/short XYZW."""
    limit = 127 if size == 1 else 32767
    attrs = {}
    for key, typ, a in (
        ("TRANSLATION", 5126, np.array([[1, 0, 0], [0, 2, 0]], "<f4")),
        ("ROTATION", 5120 if size == 1 else 5122,
         np.array([[0, 0, 0, limit], [-limit-1, 0, 0, 0]], f"<i{size}")),
        ("SCALE", 5126, np.array([[1, -2, 3], [1, 1, 1]], "<f4")),
    ):
        attrs[key] = len(doc["accessors"])
        acc = dict(bufferView=len(doc["bufferViews"]), componentType=typ,
                   count=len(a), type=f"VEC{a.shape[1]}")
        if key == "ROTATION":
            acc["normalized"] = True
        doc["accessors"].append(acc)
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=a.nbytes))
        data += a.tobytes()
    doc["buffers"][0]["byteLength"] = len(data)
    doc["nodes"] = [
        {"name": "row", "mesh": 0, "translation": [10, 3, 4], "scale": [2, 3, 4],
         "extensions": {EXT: {"attributes": attrs}}, "children": [1]},
        {"name": "child", "mesh": 0, "translation": [1, 2, 3]},
    ]
    doc["extensionsUsed"] = [EXT]
    doc["extensionsRequired"] = [EXT]
    return doc, data


class SharedMeshGLB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "demo.glb"
        self.mten = self.out.with_suffix(".mten")
        glb.write_glb(self.out, triangle())
        self.doc, self.bin = chunks(self.out)

    def assert_exact(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            self.assertEqual(a[key].shape, b[key].shape, key)
            self.assertEqual(a[key].dtype, b[key].dtype, key)
            self.assertEqual(a[key].tobytes(), b[key].tobytes(), key)

    def test_auto_flat_and_native_scene_order(self):
        self.assertNotIn("scene", glb.read_glb_auto(self.out)[1])
        for count in (1, 5):
            source = scene.street(count=count)
            # Sorted order is alpha, trash_bin; the first appearance is trash_bin.
            # At count=1 the unreferenced alpha prototype must still survive.
            source["meshes"]["alpha"] = deepcopy(source["meshes"]["trash_bin"])
            if count > 1:
                source["instances"][1]["mesh_id"] = "alpha"
            a, m = scene.compile_scene(source)
            glb.write_glb_scene(self.out, a, m)
            b, n = glb.loads_glb_auto(self.out.read_bytes())
            self.assert_exact(a, b)
            self.assertEqual(m, n)
            scene.validate_recipe(b, n)
            self.assertNotIn("glb_scene", n)
            _, flat = glb.read_glb(self.out)
            self.assertNotIn("scene_recipe", flat)
            self.assertIn("scene_mesh_sha256", flat["glb"]["omitted"])
            saved = self.out.read_bytes()
            with self.assertRaisesRegex(glb.GLBError, "write_glb_scene"):
                glb.write_glb(self.out, b, n)
            self.assertEqual(saved, self.out.read_bytes())

    def test_separate_bindings_share_all_geometry_and_images(self):
        doc, data = self.doc, self.bin
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(PIXEL)})
        doc["buffers"][0]["byteLength"] = len(data) + len(PIXEL)
        doc["images"] = [{"bufferView": len(doc["bufferViews"])-1, "mimeType": "image/png"}]
        doc["textures"] = [{"source": 0}]
        doc["materials"] = [{"name": "pigment", "normalTexture": {"index": 0}},
                            {"name": "clear", "extensions": {"KHR_materials_clearcoat": {}}}]
        doc["extensionsUsed"] = ["KHR_materials_clearcoat"]
        first = doc["meshes"][0]
        first["primitives"].append(deepcopy(first["primitives"][0]))
        second = deepcopy(first)
        doc["meshes"].append(second)
        for i, mesh in enumerate(doc["meshes"]):
            for j, p in enumerate(mesh["primitives"]):
                p.update(material=(i+j) % 2, extras={"part": j})
        doc["scenes"][0]["nodes"] = [0, 1, 2]
        doc["nodes"] = [{"mesh": i, "name": f"chair-{j}"} for j, i in enumerate((1, 0, 1))]
        payload = glb_bytes(doc, data + PIXEL)
        a, m = glb.loads_glb_auto(payload)
        self.assertEqual(a["positions"].shape, (6, 3))
        self.assertEqual(a["indices"].shape, (2, 3))
        np.testing.assert_array_equal(a["instance_mesh_ids"], [0, 0, 0])
        np.testing.assert_array_equal(a["instance_binding_ids"], [1, 0, 1])
        self.assertEqual(a["image_0"].tobytes(), PIXEL)
        for compression in ("none", "zlib"):
            codec.write(self.mten, a, m, compression=compression)
            glb.write_glb_scene(self.out, *codec.read(self.mten))
            b, n = glb.read_glb_scene(self.out)
            self.assert_exact(a, b)
            self.assertEqual(m, n)
            doc2, _ = chunks(self.out)
            self.assertEqual(len(doc2["meshes"]), 2)
            self.assertEqual(len(doc2["images"]), 1)
            for j in (0, 1):
                p, q = [mesh["primitives"][j] for mesh in doc2["meshes"]]
                self.assertEqual(p["attributes"], q["attributes"])
                self.assertEqual(p["indices"], q["indices"])
                self.assertNotEqual(p["material"], q["material"])
        b, n = glb.loads_glb_scene(payload, geometry_only=True)
        self.assertNotIn("image_0", b)
        self.assertIn("materials", n["glb_scene"]["omitted"])
        self.assertIn("images", n["glb_scene"]["omitted"])
        glb.write_glb_scene(self.out, b, n)
        self.assertNotIn("materials", chunks(self.out)[0])

    def test_gpu_signed_rotation_parent_and_noninstanced_child(self):
        for size in (1, 2):
            doc, data = gpu_input(deepcopy(self.doc), self.bin, size=size)
            payload = glb_bytes(doc, data)
            with self.assertRaisesRegex(glb.GLBError, "scene"):
                glb.loads_glb(payload)
            a, m = glb.loads_glb_auto(payload)
            poses = a["instance_transforms"]
            self.assertEqual(poses.shape, (3, 3, 4))  # not 4: no duplicate base copy
            np.testing.assert_array_equal(poses[:, :, 3], [[12, 3, 4], [10, 9, 4], [12, 9, 16]])
            np.testing.assert_array_equal(poses[0, :, :3], np.diag([2, -6, 12]))
            np.testing.assert_array_equal(poses[1, :, :3], np.diag([2, -3, -4]))
            np.testing.assert_array_equal(poses[2, :, :3], np.diag([2, 3, 4]))
            for gpu in (None, False):
                glb.write_glb_scene(self.out, a, m, gpu_instancing=gpu)
                b, n = glb.read_glb_scene(self.out)
                np.testing.assert_allclose(b["instance_transforms"], poses, atol=1e-6)
                self.assertEqual(n["glb_scene"]["nodes"]["2"]["name"], "child")
                exported, _ = chunks(self.out)
                self.assertEqual(EXT in exported.get("extensionsRequired", []), gpu is None)
                if gpu is False:
                    flat, _ = glb.read_glb(self.out)
                    self.assertEqual(len(flat["positions"]), 9)

    def test_gpu_without_translation_and_disjoint_runs(self):
        doc, data = gpu_input(self.doc, self.bin)
        attrs = doc["nodes"][0]["extensions"][EXT]["attributes"]
        del attrs["TRANSLATION"]
        a, _ = glb.loads_glb_scene(glb_bytes(doc, data))
        np.testing.assert_array_equal(a["instance_transforms"][:2, :, 3], [[10, 3, 4]] * 2)
        source = scene.street(count=5)
        source["meshes"]["a"] = deepcopy(source["meshes"]["trash_bin"])
        source["instances"][1]["mesh_id"] = "a"
        source["instances"][2]["mesh_id"] = "a"
        a, m = scene.compile_scene(source)
        glb.write_glb_scene(self.out, a, m, gpu_instancing=True)
        doc, _ = chunks(self.out)
        self.assertEqual(doc["extensionsUsed"], [EXT])
        self.assertEqual(len(doc["nodes"]), 3)
        b, n = glb.read_glb_auto(self.out)
        np.testing.assert_array_equal(b["instance_mesh_ids"], [1, 0, 0, 1, 1])
        np.testing.assert_allclose(a["instance_transforms"], b["instance_transforms"], atol=1e-6)
        self.assertEqual(m, n)

    def test_plain_marker_keeps_external_asset_and_parent_edits(self):
        glb.write_glb_scene(self.out, *mesh_library())
        doc, data = chunks(self.out)
        doc["meshes"][0]["name"] = "Renamed"
        _, m = glb.loads_glb_auto(glb_bytes(doc, data))
        self.assertEqual(m["glb_scene"]["bindings"][0]["name"], "Renamed")
        del doc["meshes"][0]["name"]
        doc["nodes"].append({"children": [0, 1, 2], "translation": [7, 0, 0]})
        doc["scenes"][0]["nodes"] = [3]
        a, m = glb.loads_glb_auto(glb_bytes(doc, data))
        self.assertIn("hierarchy", m["glb_scene"])
        np.testing.assert_array_equal(a["instance_transforms"][:, 0, 3], [7, 8, 9])

    def test_distinct_accessor_sets_and_name_collisions(self):
        mesh = self.doc["meshes"][0]
        mesh["name"] = "mesh_1"
        other = deepcopy(mesh)
        other["primitives"][0]["attributes"]["POSITION"] = len(self.doc["accessors"])
        self.doc["accessors"].append(deepcopy(self.doc["accessors"][0]))
        self.doc["meshes"].append(other)
        self.doc["nodes"].append({"mesh": 1})
        self.doc["scenes"][0]["nodes"].append(1)
        a, m = glb.loads_glb_scene(glb_bytes(self.doc, self.bin))
        self.assertEqual(len(a["positions"]), 6)
        self.assertEqual([s["id"] for s in m["scene"]["meshes"]], ["mesh_1", "mesh_1_1"])

    def test_gpu_roundtrip_reflections_and_180_degree_rotations(self):
        rng = np.random.default_rng(273)
        rows = [dict(mesh_id="trash_bin", pos=rng.uniform(-10, 10, 3).tolist(),
                     rot=rng.uniform(-180, 180, 3).tolist(),
                     scale=(rng.uniform(.01, 5, 3) * rng.choice([-1, 1], 3)).tolist())
                for _ in range(128)]
        rows += [{"mesh_id": "trash_bin", "rot": angles}
                 for angles in ([180, 0, 0], [0, 180, 0], [0, 0, 180], [0, 0, 0])]
        a, m = scene.compile_scene(dict(scene.street(1), instances=rows))
        original = a["instance_transforms"].copy()
        glb.write_glb_scene(self.out, a, m, gpu_instancing=True)
        doc, _ = chunks(self.out)
        self.assertEqual(len(doc["nodes"]), 1)
        self.assertEqual(doc["extensionsRequired"], [EXT])
        b, n = glb.read_glb_auto(self.out)
        np.testing.assert_allclose(b["instance_transforms"], original, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(a["instance_transforms"], original)
        self.assertEqual(m, n)

    def test_automatic_gpu_over_node_limit(self):
        a, m = mesh_library(65_537)
        with self.assertRaisesRegex(glb.GLBError, "Too many GLB nodes"):
            glb.write_glb_scene(self.out, a, m, gpu_instancing=False)
        glb.write_glb_scene(self.out, a, m)
        self.assertEqual(len(chunks(self.out)[0]["nodes"]), 1)
        b, n = glb.read_glb_auto(self.out)
        self.assert_exact(a, b)
        self.assertEqual(m, n)

    def test_gpu_reject_implicit_data_loss_or_invalid_instances(self):
        for mut in ("custom", "count", "undeclared", "rotation", "zero_scale", "missing_mesh"):
            doc, data = gpu_input(deepcopy(self.doc), self.bin)
            node = doc["nodes"][0]
            attrs = node["extensions"][EXT]["attributes"]
            if mut == "custom":
                attrs["_OBJECT_ID"] = 0
            elif mut == "count":
                doc["accessors"][attrs["TRANSLATION"]]["count"] = 1
            elif mut == "undeclared":
                del doc["extensionsUsed"]
            elif mut == "missing_mesh":
                del node["mesh"]
            else:
                key = "ROTATION" if mut == "rotation" else "SCALE"
                view = doc["accessors"][attrs[key]]["bufferView"]
                i = doc["bufferViews"][view]["byteOffset"]
                data = data[:i] + bytes(4) + data[i+4:]
            with self.subTest(mut=mut), self.assertRaises(glb.GLBError):
                glb.loads_glb_scene(glb_bytes(doc, data), geometry_only=True)

    def test_hierarchy_handles_world_shear_but_rejects_local_shear(self):
        self.doc["nodes"] = [
            {"mesh": 0, "scale": [2, 3, 1], "children": [1]},
            {"mesh": 0, "rotation": [0, 0, float(np.sin(np.pi/8)), float(np.cos(np.pi/8))]},
        ]
        a, m = glb.loads_glb_scene(glb_bytes(self.doc, self.bin))
        glb.write_glb_scene(self.out, a, m)
        b, _ = glb.read_glb_scene(self.out)
        np.testing.assert_allclose(a["instance_transforms"], b["instance_transforms"], atol=1e-6)
        saved = self.out.read_bytes()
        del m["glb_scene"]["hierarchy"]
        for gpu in (True, False):
            with self.assertRaisesRegex(glb.GLBError, "shear"):
                glb.write_glb_scene(self.out, a, m, gpu_instancing=gpu)
            self.assertEqual(self.out.read_bytes(), saved)

    def test_inversion_backend_failure_is_atomic(self):
        # The nonsingular input passes preflight. Simulate a later LAPACK
        # failure, which must not overwrite an already published GLB.
        self.doc["nodes"] = [{"translation": [1, 0, 0], "children": [1]}, {"mesh": 0}]
        payload = glb_bytes(self.doc, self.bin)
        a, m = glb.loads_glb_scene(payload)
        saved = self.out.read_bytes()
        with patch.object(np.linalg, "inv", side_effect=np.linalg.LinAlgError):
            with self.assertRaisesRegex(glb.GLBError, "Singular"):
                glb.loads_glb(payload)
            with self.assertRaisesRegex(glb.GLBError, "parent"):
                glb.write_glb_scene(self.out, a, m)
        self.assertEqual(self.out.read_bytes(), saved)

    def test_scene_directory_rejection(self):
        doc, data = gpu_input(self.doc, self.bin)
        a, m = glb.loads_glb_scene(glb_bytes(doc, data))
        for edit in (
            lambda s: s["bindings"][0].update(mesh=4294967296),
            lambda s: s["bindings"][0]["primitives"][0].update(material=3),
            lambda s: s["layouts"][0][0].update(face_count=3),
            lambda s: s["hierarchy"][1].update(parent=2),
            lambda s: s["hierarchy"][0].update(first=1),
            lambda s: s["nodes"].update({"1": {"name": "unsupported override"}}),
            lambda s: s.update(extras={"meshtensor_scene": {}}),
        ):
            n = deepcopy(m)
            edit(n["glb_scene"])
            with self.assertRaises(glb.GLBError):
                glb.validate_glb_scene_metadata(a, n)
        custom = dict(a, segmentation=np.arange(3, dtype="u1"))
        glb.validate_glb_scene_metadata(custom, m, allow_extra_columns=True)
        with self.assertRaisesRegex(glb.GLBError, "tensor columns"):
            glb.write_glb_scene(self.out, custom, m)

    def test_source_namespace_and_invalid_scene_marker(self):
        for key in ("scene", "glb_scene", "glb"):
            doc = dict(self.doc, extras={"meshtensor": {key: {}}})
            for mode in (glb.loads_glb_scene, glb.loads_glb):
                with self.assertRaisesRegex(glb.GLBError, "Reserved"):
                    mode(glb_bytes(doc, self.bin))
        glb.write_glb_scene(self.out, *mesh_library())
        doc, data = chunks(self.out)
        doc["extras"]["meshtensor_scene"]["map"] = [1]
        with self.assertRaisesRegex(glb.GLBError, "marker"):
            glb.loads_glb_auto(glb_bytes(doc, data))

    def test_changed_prototype_drops_stale_recipe(self):
        a, m = scene.compile_scene(scene.street(2))
        glb.write_glb_scene(self.out, a, m)
        doc, data = chunks(self.out)
        p = doc["meshes"][0]["primitives"][0]
        idx = doc["accessors"][p["attributes"]["POSITION"]]["bufferView"]
        first = doc["bufferViews"][idx]["byteOffset"]
        data = data[:first] + np.float32(2).tobytes() + data[first+4:]
        _, n = glb.loads_glb_auto(glb_bytes(doc, data))
        self.assertNotIn("scene_recipe", n)
        self.assertEqual(n["glb_scene"]["omitted"], ["scene_mesh_sha256", "scene_recipe"])


if __name__ == "__main__":
    unittest.main()

