"""Regression tests for the static GLB profile, using tiny inline meshes only."""
import base64
import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meshtensor import codec, glb


# A complete 1×1 PNG: no network, image decoder or package-resource dependency.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def triangle():
    return {
        "positions": np.eye(3, dtype="<f4"),
        "indices": np.array([[0, 1, 2]], dtype="<u4"),
        "normals": np.full((3, 3), 1 / np.sqrt(3), dtype="<f4"),
        "tangents": np.tile([1/np.sqrt(2), -1/np.sqrt(2), 0, 1], (3, 1)).astype("<f4"),
        "uv": np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4"),
    }


def chunks(file):
    data = file.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + size]), data[28 + size:]


def glb_bytes(doc, binary):
    raw = json.dumps(doc, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    binary += bytes(-len(binary) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(raw) + len(binary),
                        len(raw), b"JSON") + raw +
            struct.pack("<I4s", len(binary), b"BIN\0") + binary)


class StaticGLB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "mesh.glb"
        self.mesh = Path(tmp.name) / "mesh.mten"
        self.a = triangle()
        self.md = {"name": "чай", "tags": ["demo"], "parts": [{"count": 1}]}
        glb.write_glb(self.out, self.a, self.md)
        self.doc, self.data = chunks(self.out)

    def assert_exact(self, left, right):
        self.assertEqual(set(left), set(right))
        for field, array in left.items():
            self.assertEqual(right[field].dtype, array.dtype)
            self.assertEqual(right[field].shape, array.shape)
            self.assertEqual(array.tobytes(), right[field].tobytes(), field)

    def test_authored_semantics_and_determinism(self):
        self.assertEqual(self.doc["extras"]["meshtensor"], self.md)
        data = self.out.read_bytes()
        glb.write_glb(self.out, self.a, self.md)
        self.assertEqual(self.out.read_bytes(), data)
        arrays, metadata = glb.loads_glb(data)
        self.assert_exact(arrays, self.a)
        self.assertEqual(metadata["glb"]["omitted"], [])
        self.assertEqual(metadata["parts"], self.md["parts"])
        self.assertEqual(metadata["name"], "чай")
        self.assertEqual(self.doc["accessors"][-1]["componentType"], 5123)

    def test_world_trs_winding_normal_tangent(self):
        self.doc["nodes"] = [
            {"children": [1], "translation": [0, 0, 3]},
            {"mesh": 0, "scale": [-2, 3, 4], "translation": [1, 2, 3]},
        ]
        arrays, md = glb.loads_glb(glb_bytes(self.doc, self.data))
        self.assertEqual(md["glb"]["omitted"], ["non-mesh nodes (transforms baked)"])
        np.testing.assert_array_equal(arrays["positions"], [[-1, 2, 6], [1, 5, 6], [1, 2, 10]])
        np.testing.assert_array_equal(arrays["indices"], [[0, 2, 1]])
        normal = np.array([-1 / 2, 1 / 3, 1 / 4])
        tangent = np.array([-2, -3, 0])
        np.testing.assert_allclose(arrays["normals"][0], normal / np.linalg.norm(normal))
        np.testing.assert_allclose(arrays["tangents"][0, :3], tangent / np.linalg.norm(tangent))
        self.assertEqual(arrays["tangents"][0, 3], -1)
        i, j, k = arrays["positions"][arrays["indices"][0]]
        self.assertGreater(np.cross(j-i, k-i) @ arrays["normals"][0], 0)

    def test_matrix_quaternion_nonindexed_multi_instance(self):
        # +90 degrees about Z; translation matrix in glTF column-major order.
        self.doc["nodes"] = [
            {"mesh": 0, "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1]},
            {"mesh": 0, "rotation": [0, 0, 2**-0.5, 2**-0.5]},
        ]
        self.doc["scenes"][0]["nodes"] = [0, 1]
        del self.doc["meshes"][0]["primitives"][0]["indices"]
        a, md = glb.loads_glb(glb_bytes(self.doc, self.data))
        np.testing.assert_allclose(a["positions"], [[3, 3, 4], [2, 4, 4], [2, 3, 5],
                                                    [0, 1, 0], [-1, 0, 0], [0, 0, 1]],
                                   atol=1e-6)
        np.testing.assert_array_equal(a["indices"], [[0, 1, 2], [3, 4, 5]])
        glb.write_glb(self.out, a, md)
        result, again = glb.read_glb(self.out)
        self.assert_exact(result, a)
        self.assertEqual(md, again)

    def test_textures_clearcoat_repeated_primitives(self):
        doc, data = self.doc, self.data
        doc["extensionsUsed"] = ["KHR_materials_clearcoat"]
        doc["nodes"][0]["extras"] = {"name": "toy"}
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(PIXEL)})
        doc["buffers"][0]["byteLength"] = len(data) + len(PIXEL)
        doc["images"] = [{"bufferView": len(doc["bufferViews"])-1, "mimeType": "image/png"}]
        doc["textures"] = [{"source": 0, "sampler": 0}]
        doc["samplers"] = [{"wrapT": 33071}]
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                             "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 0.5}}}]
        prims = doc["meshes"][0]["primitives"]
        prims.append(copy.deepcopy(prims[0]))
        prims[0]["material"] = 0
        src = glb_bytes(doc, data + PIXEL)
        arrays, md = glb.loads_glb(src)
        self.assertEqual(arrays["image_0"].tobytes(), PIXEL)
        self.assertEqual(md["glb"]["materials"], doc["materials"])
        self.assertEqual(md["glb"]["nodes"][0]["extras"], doc["nodes"][0]["extras"])
        self.assertEqual(md["glb"]["primitives"][1]["vertex_start"], 3)
        for compression in ("none", "zlib"):
            codec.write(self.mesh, arrays, md, compression=compression)
            glb.write_glb(self.out, *codec.read(self.mesh))
            restored, m = glb.read_glb(self.out)
            self.assert_exact(restored, arrays)
            self.assertEqual(md, m)
        geo, gm = glb.loads_glb(src, geometry_only=True)
        self.assertNotIn("image_0", geo)
        self.assertIn("uv", geo)
        self.assertIn("materials", gm["glb"]["omitted"])
        self.assertIn("KHR_materials_clearcoat", gm["glb"]["omitted"])
        self.assertNotIn("material", gm["glb"]["primitives"][0])
        glb.write_glb(self.out, geo, gm)
        self.assertNotIn("images", chunks(self.out)[0])

    def test_reserved_restart_index_promotes_to_u32(self):
        arrays = {"positions": np.zeros((65536, 3), "<f4"),
                  "indices": np.array([[0, 1, 65535]], "<u4")}
        glb.write_glb(self.out, arrays)
        self.assertEqual(chunks(self.out)[0]["accessors"][-1]["componentType"], 5125)
        self.assert_exact(arrays, glb.read_glb(self.out)[0])

    def test_reject_inconsistent_span_or_unrepresented_tensor(self):
        a, md = glb.read_glb(self.out)
        md["glb"]["primitives"][0]["face_start"] = 1
        saved = self.out.read_bytes()
        with self.assertRaisesRegex(glb.GLBError, "partition"):
            glb.write_glb(self.out, a, md)
        self.assertEqual(saved, self.out.read_bytes())
        a["class_ids"] = np.array([3], dtype="u1")
        with self.assertRaisesRegex(glb.GLBError, "tensor columns"):
            glb.write_glb(self.out, a)
        glb.validate_glb_metadata(a, allow_extra_columns=True)

    def test_reject_nonfinite_invalid_color_and_missing_uv(self):
        arrays = triangle()
        arrays["positions"][0, 0] = np.nan
        with self.assertRaisesRegex(glb.GLBError, "Non-finite"):
            glb.write_glb(self.out, arrays)
        arrays = triangle()
        arrays["colors"] = np.ones((3, 3), dtype="<f4") * 2
        with self.assertRaisesRegex(glb.GLBError, "Colors"):
            glb.write_glb(self.out, arrays)
        a, md = glb.read_glb(self.out)
        del a["uv"]
        a["image_0"] = np.frombuffer(PIXEL, dtype="u1")
        md["glb"].update(images=[{"array": "image_0", "mimeType": "image/png"}],
                         textures=[{"source": 0}], materials=[{"normalTexture": {"index": 0}}])
        with self.assertRaisesRegex(glb.GLBError, "TEXCOORD_0"):
            glb.write_glb(self.out, a, md)

    def test_unsupported_input_policy(self):
        for update in ({"animations": [{}]}, {"skins": [{}]},
                       {"extensionsUsed": ["KHR_draco_mesh_compression"]},
                       {"buffers": [{"uri": "./geometry.bin", "byteLength": 100}]}):
            with self.subTest(update=update), self.assertRaises(glb.GLBError):
                glb.loads_glb(glb_bytes({**self.doc, **update}, self.data), geometry_only=True)
        attrs = self.doc["meshes"][0]["primitives"][0]["attributes"]
        attrs["_TEMP"] = 0
        with self.assertRaisesRegex(glb.GLBError, "Unsupported attributes"):
            glb.loads_glb(glb_bytes(self.doc, self.data))
        a, md = glb.loads_glb(glb_bytes(self.doc, self.data), geometry_only=True)
        self.assertIn("_TEMP", md["glb"]["omitted"])
        self.assert_exact(self.a, a)

    def test_optional_sections_and_reserved_metadata(self):
        arrays, meta = glb.read_glb(self.out)
        sec = meta["glb"]
        sec.update(materials=[], samplers=[], images=[], textures=[],
                   extensionsUsed=[], extensionsRequired=[])
        glb.write_glb(self.out, arrays, meta)
        doc, _ = chunks(self.out)
        for key in ("materials", "samplers", "images", "textures",
                    "extensionsUsed", "extensionsRequired"):
            self.assertNotIn(key, doc)
        sec["nodes"][0]["translation"] = [2, 3, 4]
        with self.assertRaisesRegex(glb.GLBError, "Unrepresentable node"):
            glb.write_glb(self.out, arrays, meta)
        del sec["nodes"][0]["translation"]
        sec["extras"] = {"meshtensor": {"units": "cm"}}
        with self.assertRaisesRegex(glb.GLBError, "reserved"):
            glb.write_glb(self.out, arrays, meta)

    def test_declared_texture_transform_and_unlit(self):
        a, md = glb.read_glb(self.out)
        sec = md["glb"]
        a["image_0"] = np.frombuffer(PIXEL, dtype="u1")
        sec["images"] = [{"array": "image_0", "mimeType": "image/png"}]
        sec["textures"] = [{"source": 0}]
        sec["extensionsUsed"] = ["KHR_materials_unlit", "KHR_texture_transform"]
        sec["extensionsRequired"] = ["KHR_texture_transform"]
        offset = {"offset": [0.25, 0.5], "texCoord": 0}
        tex = {"index": 0, "extensions": {"KHR_texture_transform": offset}}
        sec["materials"] = [{"extensions": {"KHR_materials_unlit": {}},
                             "pbrMetallicRoughness": {"baseColorTexture": tex}}]
        sec["primitives"][0]["material"] = 0
        glb.write_glb(self.out, a, md)
        restored, meta = glb.read_glb(self.out)
        self.assert_exact(a, restored)
        self.assertEqual(meta, md)
        offset["texCoord"] = 1
        with self.assertRaisesRegex(glb.GLBError, "TEXCOORD_0"):
            glb.write_glb(self.out, a, md)
        offset["texCoord"] = 0
        sec["textures"][0]["source"] = 5
        with self.assertRaisesRegex(glb.GLBError, "texture source"):
            glb.write_glb(self.out, a, md)

    def test_geometry_only_marks_scene_and_appearance_omissions(self):
        self.doc.update(cameras=[{"type": "perspective"}],
                        images=[{"uri": "remote-image.png"}])
        self.doc["scenes"].append({"nodes": [0]})
        self.doc["scene"] = 1
        with self.assertRaises(glb.GLBError):
            glb.loads_glb(glb_bytes(self.doc, self.data))
        a, m = glb.loads_glb(glb_bytes(self.doc, self.data), geometry_only=True)
        self.assert_exact(a, self.a)
        self.assertEqual(m["glb"]["source_scene"], 1)
        self.assertEqual(m["glb"]["omitted"], ["cameras", "images", "inactive scenes"])

    def test_json_and_numeric_boundaries(self):
        raw = self.out.read_bytes()
        with self.assertRaisesRegex(glb.GLBError, "GLB JSON"):
            glb.loads_glb(raw[:20] + bytes([255]) + raw[21:])
        for value in (float("inf"), "invalid:" + chr(0xD800), ["a" * 1024] * 8192):
            with self.assertRaisesRegex(glb.GLBError, "JSON"):
                glb.write_glb(self.out, self.a, {"bad": value})
        self.assertEqual(raw, self.out.read_bytes())
        self.doc["nodes"][0]["translation"] = [0, 10**400, 0]
        with self.assertRaisesRegex(glb.GLBError, "translation"):
            glb.loads_glb(glb_bytes(self.doc, self.data))

    def test_root_and_mesh_extras_camera_and_partial_provenance(self):
        self.doc.update(cameras=[{}], extras={"meshtensor": {
            "recipe_mesh_sha256": "stale", "scene_mesh_sha256": "stale"}, "keep": 3})
        self.doc["nodes"][0]["camera"] = 0
        self.doc["meshes"][0].update(name="triangle", extras=[1, 3])
        a, m = glb.loads_glb(glb_bytes(self.doc, self.data), geometry_only=True)
        self.assertEqual(m["glb"]["omitted"], ["cameras", "recipe_mesh_sha256",
                                               "scene_mesh_sha256"])
        glb.write_glb(self.out, a, m)
        doc, _ = chunks(self.out)
        self.assertEqual(doc["extras"], {"keep": 3})
        self.assertEqual(doc["meshes"][0]["extras"], [1, 3])
        self.assertEqual(doc["meshes"][0]["name"], "triangle")
        self.doc["extras"] = [False, 2]
        a, m = glb.loads_glb(glb_bytes(self.doc, self.data), geometry_only=True)
        glb.write_glb(self.out, a, m)
        self.assertEqual(chunks(self.out)[0]["extras"], [False, 2])

    def test_malformed_structure(self):
        for edit in (
            lambda d: d["nodes"][0].update(children=[0]),
            lambda d: d["nodes"][0].update(scale=[1, 0, 1]),
            lambda d: d["accessors"][0].update(count=999999999),
            lambda d: d["accessors"][0].update(sparse={}),
            lambda d: d["accessors"][0].update(byteOffset=2),
            lambda d: d["bufferViews"][0].update(byteStride=4),
            lambda d: d["bufferViews"][0].update(byteLength=10**8),
            lambda d: d["meshes"][0]["primitives"][0].update(mode=1),
            lambda d: d["meshes"][0]["primitives"][0].update(indices=-1),
        ):
            d = copy.deepcopy(self.doc)
            edit(d)
            with self.assertRaises(glb.GLBError):
                glb.loads_glb(glb_bytes(d, self.data))
        raw = self.out.read_bytes()
        for invalid in (raw[:-1], raw + b"x", b"nope" + raw[4:], raw[:11]):
            with self.assertRaises(glb.GLBError):
                glb.loads_glb(invalid)


if __name__ == "__main__":
    unittest.main()
