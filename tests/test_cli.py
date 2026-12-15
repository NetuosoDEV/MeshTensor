import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meshtensor import cli, codec


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.demo = self.root / "Модель тест.mten"

    def invoke(self, *args, ok=True):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = cli.main([str(x) for x in args])
        self.assertEqual(status, 0 if ok else 2, stderr.getvalue())
        if ok:
            self.assertEqual(stderr.getvalue(), "")
            return json.loads(stdout.getvalue())
        self.assertEqual(stdout.getvalue(), "")
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertTrue(stderr.getvalue().startswith("mten: "))

    def test_module_entrypoint(self):
        result = subprocess.run([sys.executable, "-m", "meshtensor", "demo", self.demo],
                                check=True, capture_output=True)
        data = json.loads(result.stdout)
        self.assertEqual(data["path"], str(self.demo))
        self.assertEqual(data["bytes"], self.demo.stat().st_size)
        self.assertEqual(data["triangles"], 3252)
        self.assertEqual(result.stderr, b"")

    def test_inspect_verify_and_metadata(self):
        self.invoke("demo", self.demo, "--compact")
        summary = self.invoke("info", self.demo)
        self.assertEqual(summary["metadata"]["part_count"], 18)
        self.assertTrue(summary["metadata"]["has_recipe"])
        self.assertNotIn("recipe", summary["metadata"])
        self.assertTrue(self.invoke("validate", self.demo)["valid"])
        self.assertEqual(self.invoke("info", self.demo, "--full"), codec.inspect(self.demo))
        self.assertEqual(len(self.invoke("parts", self.demo)["parts"]), 18)
        self.assertEqual(self.invoke("parts", self.demo, "--part", "tip")["span"]["id"], "tip")
        self.invoke("parts", self.demo, "--part", "absent", ok=False)

    def test_build_edit_and_export(self):
        json_path, edited = self.root/"original.json", self.root/"edit.mten"
        recompiled = self.root/"recompiled.mten"
        self.invoke("demo", self.demo)
        self.invoke("source", self.demo, json_path)
        self.invoke("build", json_path, recompiled)
        self.assertEqual(self.demo.read_bytes(), recompiled.read_bytes())
        patch = '{"color":"#FF0044","size":[0.2,0.2,0.2]}'
        self.invoke("edit", self.demo, edited, "--part", "tip", "--set", patch, "--compact")
        new = self.invoke("parts", edited, "--part", "tip")["declaration"]
        self.assertEqual(new["color"], "#FF0044")
        self.assertEqual(new["size"], [0.2]*3)
        self.assertTrue(self.invoke("validate", edited)["valid"])

    def test_glb_roundtrip(self):
        path, reimport = self.root/"scene.glb", self.root/"scene.mten"
        self.invoke("demo", self.demo)
        self.invoke("unpack", self.demo, path)
        status = self.invoke("pack", path, reimport, "--compact", "--name", "机器人",
                             "--description", "static toy", "--label", "toy", "--label", "green")
        self.assertEqual(status["omitted"], [])
        a, old = codec.read(self.demo, mmap=False)
        b, new = codec.read(reimport, mmap=False)
        self.assertEqual(new["name"], "机器人")
        self.assertEqual(new["labels"], ["toy", "green"])
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertTrue(self.invoke("validate", reimport)["valid"])

    def test_enriched_glb_is_valid_but_not_silently_exported(self):
        glb, source, labeled = self.root/"toy.glb", self.root/"toy.mten", self.root/"labeled.mten"
        self.invoke("demo", self.demo)
        self.invoke("unpack", self.demo, glb)
        self.invoke("pack", glb, source)
        arrays, meta = codec.read(source)
        arrays["face_classes"] = np.zeros(len(arrays["indices"]), dtype="u1")
        codec.write(labeled, arrays, meta)
        self.assertTrue(self.invoke("validate", labeled)["valid"])
        self.invoke("unpack", labeled, self.root/"discard.glb", ok=False)
        self.assertFalse((self.root/"discard.glb").exists())

    def test_sketch(self):
        self.invoke("demo", self.demo, "--compact")
        image = self.invoke("sketch", self.demo, "--resolution", 24)
        self.assertEqual(image, self.invoke("sketch", self.demo, "--resolution", 24))
        self.assertLessEqual(len(json.dumps(image)), 4096)
        self.assertEqual(set(image["views"]), {"+X", "+Y", "+Z"})
        for view in image["views"].values():
            self.assertEqual(len(view["rows"]), 24)
            self.assertTrue(all(len(row) == 24 for row in view["rows"]))
            self.assertTrue(any(row.strip() for row in view["rows"]))
        for invalid in (7, 25):
            self.invoke("sketch", self.demo, "--resolution", invalid, ok=False)

    def test_sketch_planar_orientation(self):
        xyz = np.array([[0,0,0],[1,0,0],[0,1,0]], dtype="<f4")
        idx = np.array([[0,1,2]], dtype="<u4")
        codec.write(self.demo, {"positions": xyz, "indices": idx})
        self.assertEqual(self.invoke("validate", self.demo)["columns"], 2)
        image = self.invoke("sketch", self.demo)
        rows = image["views"]["+Z"]["rows"]
        self.assertTrue(rows[0][0].strip())
        self.assertTrue(rows[-1][-1].strip())
        self.assertFalse(rows[0][-1].strip())
        self.assertTrue(rows[-1][0].strip())

    def test_sample_and_column(self):
        self.invoke("demo", self.demo, "--compact")
        a, b, c = [self.root/f"{p}.npy" for p in "abc"]
        for path in (a, b):
            out = self.invoke("sample", self.demo, path, "--count", 128, "--seed", 10)
            self.assertEqual(out["shape"], [128, 3])
        self.assertEqual(a.read_bytes(), b.read_bytes())
        out = self.invoke("column", self.demo, "indices", c)
        self.assertEqual(out["dtype"], "<u4")
        np.testing.assert_array_equal(np.load(c), codec.read(self.demo, mmap=False)[0]["indices"])
        self.invoke("column", self.demo, "missing", self.root/"none.npy", ok=False)

    def test_repack_is_lossless(self):
        self.invoke("demo", self.demo)
        compact, raw = self.root/"z", self.root/"r"
        self.invoke("repack", self.demo, compact, "--compact")
        self.invoke("repack", compact, raw)
        self.assertLess(compact.stat().st_size, raw.stat().st_size)
        self.assertEqual(self.demo.read_bytes(), raw.read_bytes())

    def test_existing_input_and_output_protection(self):
        self.invoke("demo", self.demo)
        before = self.demo.read_bytes()
        self.invoke("demo", self.demo, "--compact", ok=False)
        self.invoke("repack", self.demo, self.demo, "--force", ok=False)
        self.assertEqual(self.demo.read_bytes(), before)
        self.invoke("demo", self.demo, "--compact", "--force")
        self.assertNotEqual(self.demo.read_bytes(), before)

    def test_failures_leave_no_output(self):
        corrupt, out = self.root/"bad.mten", self.root/"out.npy"
        self.invoke("demo", self.demo)
        corrupt.write_bytes(self.demo.read_bytes()[:-1])
        self.invoke("validate", corrupt, ok=False)
        self.invoke("sample", corrupt, out, "--count", 8, ok=False)
        self.invoke("sample", self.demo, out, "--count", 1_000_001, ok=False)
        self.invoke("sample", self.demo, out, "--count", 4, "--seed", -2, ok=False)
        self.invoke("build", self.demo, out, ok=False)
        self.invoke("pack", corrupt, out, ok=False)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
