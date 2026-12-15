import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meshtensor import codec, recipe


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.sample = {"schema": "mten.recipe/1", "name": "Тест",
                       "parts": [{"id": "one", "shape": "box", "size": [1.0, 2.0, 3.0]}]}

    def test_basic_shapes_and_normals(self):
        for shape, counts in [("box", (24, 12)), ("sphere", (266, 528)),
                              ("cylinder", (98, 96))]:
            with self.subTest(shape=shape):
                part = self.sample["parts"][0]
                part.update(shape=shape, color="#FF0040", at=[5, -1, 7],
                            rotation=[-90, 17, 44])
                cols, md = recipe.compile_recipe(self.sample)
                p, f, n, c = [cols[k] for k in ["positions", "indices", "normals", "colors"]]
                self.assertEqual((len(p), len(f)), counts)
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
                a, b, d = p[f].transpose(1, 0, 2)
                cross = np.cross(b-a, d-a)
                self.assertTrue(np.all((cross * n[f[:, 0]]).sum(axis=1) > 0))
                self.assertTrue(np.all((cross * (a-part["at"])).sum(axis=1) > 0))
                np.testing.assert_allclose(c[0], [1, 0, 0.051269458, 1], atol=1e-6)
                self.assertEqual(md["units"], "m")
                self.assertEqual(md["up_axis"], "Y")
                self.assertEqual(recipe.extract_recipe(cols, md), self.sample)

    def test_segments_and_spans(self):
        parts = self.sample["parts"]
        for n in (8, 12, 24, 64, 128):
            for k in ("sphere", "cylinder"):
                parts.append({"id": k + str(n), "shape": k, "size": [1, 1, 1], "segments": n})
        arrays, meta = recipe.compile_recipe(self.sample)
        nv = nf = 0
        for cfg, span in zip(parts, meta["parts"], strict=True):
            self.assertEqual(span["id"], cfg["id"])
            self.assertEqual(span["vertex_start"], nv)
            self.assertEqual(span["face_start"], nf)
            faces = arrays["indices"][nf:nf+span["face_count"]]
            self.assertGreaterEqual(int(faces.min()), nv)
            nv += span["vertex_count"]
            nf += span["face_count"]
            self.assertLess(int(faces.max()), nv)
        self.assertEqual(nv, len(arrays["positions"]))
        self.assertEqual(nf, len(arrays["indices"]))

    def test_numeric_and_label_validation(self):
        for patch in [{"id": "unsafe name"}, {"shape": "unknown"}, {"size": [-1, 0, 2]},
                      {"color": "#F00"}, {"at": [0, True, 0]}, {"rotation": [1, 2]},
                      {"extra": 1}, {"size": [1, float("nan"), 1]}, {"segments": 8},
                      {"shape": "sphere", "segments": 9},
                      {"size": [1e-8]*3, "at": [100000]*3}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                value = copy.deepcopy(self.sample)
                value["parts"][0].update(patch)
                recipe.compile_recipe(value)
        for change in ({"schema": "other"}, {"parts": []}, {"labels": "abc"},
                       {"parts": self.sample["parts"] * 2}, {"other": "x"}):
            with self.assertRaises(ValueError):
                recipe.compile_recipe({**self.sample, **change})

    def test_bounded_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.json"
            for raw in (b'{"id":"a","id":"b"}', b' ' * (recipe.MAX_RECIPE_BYTES+1),
                        b'[' * 5000 + b']' * 5000, b"[]", b"{bad}"):
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    recipe.read_recipe(path)
        with self.assertRaises(ValueError):
            recipe.read_patch('{"color":"#FF0000","color":"#00FF00"}')

    def test_edit_isolation_and_provenance(self):
        arrays, meta = recipe.compile_recipe(recipe.read_recipe())
        modified, m2 = recipe.edit_part(arrays, meta, "tip", {"color": "#00FF00"})
        span = next(p for p in meta["parts"] if p["id"] == "tip")
        verts = slice(span["vertex_start"], span["vertex_start"] + span["vertex_count"])
        compare = np.ones(len(arrays["positions"]), bool)
        compare[verts] = False
        np.testing.assert_array_equal(modified["colors"][compare], arrays["colors"][compare])
        np.testing.assert_array_equal(modified["colors"][verts, 1], 1.)
        np.testing.assert_array_equal(modified["positions"], arrays["positions"])
        np.testing.assert_array_equal(modified["indices"], arrays["indices"])
        self.assertNotEqual(m2["recipe"], meta["recipe"])
        recipe.extract_recipe(modified, m2)
        with self.assertRaises(ValueError):
            recipe.extract_recipe(modified, meta)
        with self.assertRaises(ValueError):
            recipe.edit_part({**arrays, "class_id": np.ones(2)}, meta, "tip", {"at": [1,2,3]})
        with self.assertRaises(ValueError):
            recipe.edit_part(arrays, {**meta, "other": 1}, "tip", {"at": [1,2,3]})
        with self.assertRaises(ValueError):
            recipe.edit_part(arrays, meta, "ghost", {"size": [1,1,1]})

    def test_raw_and_compact_rebuild(self):
        source = recipe.read_recipe()
        arrays, meta = recipe.compile_recipe(source)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("none", "zlib"):
                path = Path(tmp) / f"{mode}.mten"
                codec.write(path, arrays, meta, compression=mode)
                data, doc = codec.read(path, mmap=False)
                self.assertEqual(recipe.extract_recipe(data, doc), source)
                self.assertEqual(doc["parts"], meta["parts"])
                for name in data:
                    self.assertEqual(data[name].tobytes(), arrays[name].tobytes())


if __name__ == "__main__":
    unittest.main()
