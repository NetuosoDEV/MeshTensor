"""Independent static-scene parity checks for coordinates, bindings and budgets."""
from __future__ import annotations

from copy import deepcopy
import itertools
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from meshtensor import codec, glb, ml, scene
from tests.test_audit_wire import two_meshes, wire
from tests.test_validation_glb import interleaved_glb


def split_glb(image):
    magic, version, total, n, tag = struct.unpack_from("<4sIII4s", image)
    assert (magic, version, total, n % 4, tag) == (b"glTF", 2, len(image), 0, b"JSON")
    length, kind = struct.unpack_from("<I4s", image, n + 20)
    assert (kind, length % 4, length + n + 28) == (b"BIN\x00", 0, total)
    return json.loads(image[20:20 + n]), image[28 + n:]


def join_glb(doc, data):
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(js) + len(data), len(js), b"JSON")
            + js + struct.pack("<I4s", len(data), b"BIN\x00") + data)


def nested_scene_glb():
    """One vertex stream, two materials, three instances, one mirrored child."""
    doc, data = split_glb(interleaved_glb())
    doc["materials"] = [
        {"name": "red", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}},
        {"name": "green", "pbrMetallicRoughness": {"baseColorFactor": [0, 1, 0, 1]}},
    ]
    doc["meshes"].append(deepcopy(doc["meshes"][0]))
    for i, mesh in enumerate(doc["meshes"]):
        mesh["primitives"][0]["material"] = i
        mesh["name"] = f"mesh{i}"
    doc["scenes"] = [{"nodes": [0, 3]}]
    doc["nodes"] = [
        {"translation": [10, -2, 3], "children": [1, 2]},
        {"name": "reversed", "mesh": 0, "scale": [-2, 3, 1]},
        {"name": "shifted", "mesh": 1, "translation": [0, 2, -3], "scale": [1, 2, 4]},
        {"name": "turned", "mesh": 0, "matrix": [0, 1, 0, 0, -1, 0, 0, 0,
                                                 0, 0, 1, 0, -3, 1, 2, 1]},
    ]
    return join_glb(doc, data)


def draw_nodes(doc):
    """Read just this fixture's ordinary glTF nodes, with or without a parent."""
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    todo = [(i, np.eye(4)) for i in reversed(roots)]
    visited = set()
    while todo:
        i, parent = todo.pop()
        assert i not in visited
        visited.add(i)
        node = doc["nodes"][i]
        if "matrix" in node:
            local = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        else:
            local = np.eye(4)
            x, y, z, w = node.get("rotation", [0, 0, 0, 1])
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            rotation = np.eye(3) + 2 * (w * skew + skew @ skew)
            local[:3, :3] = rotation * node.get("scale", [1, 1, 1])
            local[:3, 3] = node.get("translation", [0, 0, 0])
        world = parent @ local
        if "mesh" in node:
            yield node, world
        todo.extend((j, world) for j in reversed(node.get("children", [])))


class SceneAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "mesh.mten"

    def test_source_roundtrips_word_for_word(self):
        # Euler angles are not unique. Compare the resulting binary32 matrices
        # and the identity of each instance, not a particular decomposition.
        rng = np.random.default_rng(6002)
        rows = [{"mesh_id": "trash_bin", "pos": rng.uniform(-100, 100, 3).tolist(),
                 "rot": rng.uniform(-180, 180, 3).tolist(),
                 "scale": (rng.uniform(.01, 10, 3) * rng.choice([-1, 1], 3)).tolist()}
                for _ in range(128)]
        rotations = [(0, 0, 0), (90, 0, 0), (0, 90, 0), (0, -90, 0),
                     (0, 180, 0), (90, -90, 180), (-45, 90, 35), (0, 270, 0)]
        rows += [{"mesh_id": "trash_bin", "rot": list(r), "scale": list(s)}
                 for r in rotations for s in itertools.product((-1, 1), repeat=3)]
        rows.append({"mesh_id": "trash_bin",
                     "matrix": [[-1.25, .25, 0., -0.], [0, 2, .2, 0], [0, 0, -3, 1]]})
        a, m = scene.compile_scene(dict(scene.street(), instances=rows))
        before = {k: v.tobytes() for k, v in a.items()}
        source = scene.extract_scene(a, m)
        rebuilt, _ = scene.compile_scene(json.loads(json.dumps(source, allow_nan=False)))
        self.assertEqual({k: v.tobytes() for k, v in rebuilt.items()}, before)
        for i in (0, 128, 192):
            b, _ = scene.edit_instance(a, m, i, {"pos": [11, 22, 33]})
            expected = a["instance_transforms"].copy()
            expected[i, :, 3] = [11, 22, 33]
            self.assertEqual(b["instance_transforms"].tobytes(), expected.tobytes())
        self.assertEqual({k: v.tobytes() for k, v in a.items()}, before)

    def test_flatten_directions_indices_and_vertex_features(self):
        a, m = two_meshes()
        a["feature"] = np.arange(6, dtype="<i2")[:, None]
        self.path.write_bytes(wire(a, m))
        attrs = ("normals", "tangents", "feature")
        unique = ml.load_scene(self.path, attributes=attrs, mmap=False)
        self.assertEqual(tuple(unique["mesh_ids"]), ("slope", "ground"))
        np.testing.assert_array_equal(unique["vertex_ptr"], [0, 3, 6])
        np.testing.assert_array_equal(unique["face_ptr"], [0, 1, 2])
        np.testing.assert_array_equal(unique["instance_mesh_ids"], [1, 0, 0])
        with self.assertRaises(ValueError):
            ml.load_mesh(self.path, mmap=False)

        flat = ml.flatten_scene(a, m, attributes=attrs)
        loaded = ml.load_scene(self.path, attributes=attrs, flatten=True, mmap=False)
        for name in ("positions", "indices", "vertex_ptr", "face_ptr", *attrs):
            np.testing.assert_array_equal(flat[name], loaded[name])
        np.testing.assert_array_equal(flat["positions"], [
            [10, -1, 0], [10, -1, 2], [12, -1, 0],
            [1, 2, 3], [-1, 2, 3], [1, 5, 3.5],
            [3, -2, 0], [3, -1, 0], [2, -2, 1],
        ])
        np.testing.assert_array_equal(flat["indices"], [[0, 1, 2], [3, 5, 4], [6, 7, 8]])
        self.assertEqual(flat["indices"].dtype, np.int64)
        np.testing.assert_array_equal(flat["feature"][:, 0], [3, 4, 5, 0, 1, 2, 0, 1, 2])
        np.testing.assert_array_equal(flat["vertex_ptr"], [0, 3, 6, 9])
        np.testing.assert_array_equal(flat["face_ptr"], [0, 1, 2, 3])
        np.testing.assert_array_equal(flat["tangents"], [[0, 0, 1, -1]] * 3
                                      + [[-1, 0, 0, -1]] * 3 + [[0, 1, 0, 1]] * 3)
        # Derive the correct normal independently from the oriented world edges.
        p, q, r = flat["positions"][flat["indices"]].astype(np.float64).transpose(1, 0, 2)
        n = np.cross(q - p, r - p)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        np.testing.assert_allclose(flat["normals"], np.repeat(n, 3, axis=0), rtol=0, atol=1e-6)

    def test_expansion_limit_and_references(self):
        a, m = two_meshes()
        # More than 1 KiB of flattened positions alone, but the stored data is tiny.
        a["instance_mesh_ids"] = np.tile(a["instance_mesh_ids"], 12)
        a["instance_transforms"] = np.tile(a["instance_transforms"], (12, 1, 1))
        with self.assertRaises(ValueError):
            ml.flatten_scene(a, m, max_bytes=1024)
        self.assertEqual(len(ml.flatten_scene(a, m, max_bytes=1 << 20)["positions"]), 108)
        bad = a["instance_mesh_ids"].copy()
        bad[-1] = 2
        with self.assertRaises(ValueError):
            ml.flatten_scene(dict(a, instance_mesh_ids=bad), m, max_bytes=1 << 20)

    def test_generated_affines_and_reframe(self):
        a, m = two_meshes()
        rng = np.random.default_rng(6002)
        count = 512
        ids = rng.integers(2, size=count, dtype="u4")
        basis = np.eye(3) + rng.uniform(-.3, .3, (count, 3, 3))
        basis[:, 0] *= rng.choice([-1, 1], size=count)[:, None]
        t = np.concatenate((basis, rng.uniform(-6, 6, (count, 3, 1))), axis=2)
        a.update(instance_mesh_ids=ids, instance_transforms=t.astype("<f4"))
        attrs = ("normals", "tangents")
        flat = ml.flatten_scene(a, m, attributes=attrs)
        size = sum(x.nbytes for x in flat.values() if isinstance(x, np.ndarray))
        ml.flatten_scene(a, m, attributes=attrs, max_bytes=size)
        with self.assertRaises(ValueError):
            ml.flatten_scene(a, m, attributes=attrs, max_bytes=size - 1)
        instances, meshes = ml.instance_targets(flat, np.arange(count))
        np.testing.assert_array_equal(instances, np.arange(count))
        np.testing.assert_array_equal(meshes, ids)
        for d in (flat, ml.reframe(flat, axes=(-3, 1, 2), scale=.1)):
            transform = d["instance_transforms"][:, :, :3].astype(np.float64)
            source = np.array([[0., -1., 1.], [0., 1., 0.]])[ids]
            normals = np.einsum("bji,bj->bi", np.linalg.inv(transform), source)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            np.testing.assert_allclose(normals, d["normals"][::3], atol=1e-6, rtol=0)
            p, q, r = d["positions"][d["indices"]].astype(np.float64).transpose(1, 0, 2)
            edge_normal = np.cross(q - p, r - p)
            edge_normal /= np.linalg.norm(edge_normal, axis=1, keepdims=True)
            np.testing.assert_allclose(edge_normal, normals, atol=1e-5, rtol=0)

    def test_flat_recipe_is_not_attached_to_a_different_profile_or_pose(self):
        src = (Path(__file__).resolve().parents[1] / "examples" / "relay.glb").read_bytes()
        original, author = glb.loads_glb_auto(src)
        keys = {"recipe", "recipe_mesh_sha256", "parts"}
        self.assertTrue(keys <= author.keys())
        doc, data = split_glb(src)
        doc["nodes"][0]["translation"] = [1, 2, 3]
        moved, flat = glb.loads_glb(join_glb(doc, data))
        np.testing.assert_allclose(moved["positions"], original["positions"] + [1, 2, 3],
                                   atol=3e-7, rtol=0)
        _, shared = glb.loads_glb_scene(src)
        for metadata, profile in ((flat, "glb"), (shared, "glb_scene")):
            self.assertTrue(keys.isdisjoint(metadata))
            self.assertTrue(keys <= set(metadata[profile]["omitted"]))

    def test_glb_shared_streams_materials_and_transforms(self):
        src = nested_scene_glb()
        a, m = glb.loads_glb_scene(src)
        self.assertEqual((len(a["positions"]), len(a["indices"])), (3, 1))
        self.assertEqual(len(m["scene"]["meshes"]), 1)
        np.testing.assert_array_equal(a["instance_mesh_ids"], [0, 0, 0])
        expected = np.array([
            [[-2, 0, 0, 10], [0, 3, 0, -2], [0, 0, 1, 3]],
            [[1, 0, 0, 10], [0, 2, 0, 0], [0, 0, 4, 0]],
            [[0, -1, 0, -3], [1, 0, 0, 1], [0, 0, 1, 2]],
        ], dtype=np.float32)
        np.testing.assert_array_equal(a["instance_transforms"], expected)
        bindings = m["glb_scene"]["bindings"]
        refs = a["instance_binding_ids"]
        self.assertEqual(len(bindings), 2)
        self.assertEqual([bindings[i]["primitives"][0]["material"] for i in refs], [0, 1, 0])
        ref = refs.copy()
        ref[0] = len(bindings)
        with self.assertRaises(ValueError):
            glb.validate_glb_scene_metadata(dict(a, instance_binding_ids=ref), m)

        expected_world = [
            [10, -2, 3], [8, -2, 3], [10, 1, 3],
            [10, 0, 0], [11, 0, 0], [10, 2, 0],
            [-3, 1, 2], [-3, 2, 2], [-4, 1, 2],
        ]
        path = self.path.with_suffix(".glb")
        for mode in ("none", "zlib"):
            with self.subTest(mode=mode):
                codec.write(self.path, a, m, compression=mode)
                b, md = codec.read(self.path, mmap=False)
                glb.write_glb_scene(path, b, md)
                doc, _ = split_glb(path.read_bytes())
                self.assertEqual(doc["materials"], split_glb(src)[0]["materials"])
                # Independently check glTF's column-major matrices, material
                # bindings and shared geometry at the interchange boundary.
                nodes, matrices = zip(*draw_nodes(doc))
                self.assertEqual([n["name"] for n in nodes], ["reversed", "shifted", "turned"])
                prims = [doc["meshes"][n["mesh"]]["primitives"][0] for n in nodes]
                self.assertEqual([p["material"] for p in prims], [0, 1, 0])
                self.assertEqual(len({p["attributes"]["POSITION"] for p in prims}), 1)
                for mat, row in zip(matrices, expected, strict=True):
                    np.testing.assert_array_equal(mat[:3], row)
                    np.testing.assert_array_equal(mat[3], [0, 0, 0, 1])

                attrs = ("uv", "colors", "normals")
                flat = ml.load_scene(self.path, attributes=attrs, flatten=True, mmap=False)
                exported, _ = glb.read_glb(path)
                np.testing.assert_array_equal(flat["positions"], expected_world)
                np.testing.assert_array_equal(flat["indices"], [[0, 2, 1], [3, 4, 5], [6, 7, 8]])
                for key in ("positions", "indices", *attrs):
                    np.testing.assert_array_equal(flat[key], exported[key])


if __name__ == "__main__":
    unittest.main()
