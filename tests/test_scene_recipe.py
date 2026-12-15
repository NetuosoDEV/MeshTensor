"""Integration and authoring checks specific to the instanced recipe profile."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from meshtensor import cli, codec, ml, recipe, scene

ROOT = Path(__file__).resolve().parents[1]


def mixed():
    source = scene.street(4)
    # Lexicographic order deliberately differs from insertion order.
    source["meshes"]["seat"] = recipe.read_recipe(ROOT/"examples/seat.json")
    source["instances"].append({"mesh_id": "seat", "pos": [3, 0, -4],
                                "rot": [23, -41.5, 13], "scale": [-2, .7, 1]})
    return source


class PrototypeTests(unittest.TestCase):
    def test_no_instance_json_or_repeated_vertices(self):
        for count in (1, 1000):
            a, md = scene.compile_scene(scene.street(count))
            self.assertTrue(codec.is_scene(md))
            self.assertEqual(len(md["scene"]["meshes"]), 1)
            self.assertNotIn("instances", md["scene_recipe"])
            self.assertEqual(a["positions"].shape, (424, 3))
            self.assertEqual(a["indices"].shape, (320, 3))
            self.assertEqual(a["instance_mesh_ids"].dtype.str, "<u4")
            self.assertEqual(a["instance_transforms"].shape, (count, 3, 4))
            self.assertEqual(sum(a[k].nbytes for k in scene._INSTANCE_FIELDS), count*52)
            self.assertTrue((a["instance_mesh_ids"] == 0).all())
            if count == 1:
                first = md
            else:
                self.assertEqual(first, md)

    def test_lid_patch_is_shared_not_duplicated(self):
        a, md = scene.compile_scene(scene.street(1000))
        saved = copy.deepcopy(md)
        new, new_md = scene.edit_asset(a, md, "trash_bin", "lid", {"color": "#FF0000"})
        self.assertEqual(saved, md)
        for field in a:
            if field != "colors":
                self.assertEqual(a[field].tobytes(), new[field].tobytes())
        expected = np.arange(48,72)
        actual = np.flatnonzero(np.any(a["colors"] != new["colors"], axis=1))
        np.testing.assert_array_equal(actual, expected)
        flat = ml.flatten_scene(new, new_md, attributes=("colors",))
        self.assertEqual(flat["positions"].shape, (424000, 3))
        all_lids = flat["colors"].reshape(1000,424,4)[:,48:72,:]
        self.assertTrue((all_lids == [1,0,0,1]).all())
        scene.validate_recipe(new, new_md)

    def test_one_asset_replaced_global_offsets_rebased(self):
        a, md = scene.compile_scene(mixed())
        self.assertEqual([m["id"] for m in md["scene"]["meshes"]], ["seat","trash_bin"])
        old_offset = md["scene"]["meshes"][1]["vertex_start"]
        # Preserve an unaffected prototype's final f32 bit, not just a close float.
        q = a["positions"][old_offset, 0]
        a["positions"][old_offset,0] = np.nextafter(q, np.float32(0))
        md["scene_mesh_sha256"] = recipe._digest(a)
        new, new_md = scene.replace_asset(a, md, "seat", recipe.read_recipe())
        offset = new_md["scene"]["meshes"][1]["vertex_start"]
        self.assertNotEqual(old_offset, offset)
        self.assertEqual(new["positions"][offset:].tobytes(), a["positions"][old_offset:].tobytes())
        for field in scene._INSTANCE_FIELDS:
            self.assertEqual(a[field].tobytes(), new[field].tobytes())
        self.assertEqual(scene.extract_asset(new, new_md, "seat")["name"], "Relay")
        codec.validate_scene(new, new_md)
        self.assertEqual(new["indices"][-320:].min(), offset)

    def test_moving_one_instance_preserves_mesh_and_other_rows(self):
        a, md = scene.compile_scene(mixed())
        b, mb = scene.edit_instance(a, md, 2, {"mesh_id":"seat","pos":[0., 11., 2.]})
        for field in recipe._CORE:
            np.testing.assert_array_equal(a[field], b[field])
        np.testing.assert_array_equal(a["instance_mesh_ids"], [1,1,1,1,0])
        np.testing.assert_array_equal(b["instance_mesh_ids"], [1,1,0,1,0])
        np.testing.assert_array_equal(b["instance_transforms"][2,:,3], [0,11,2])
        np.testing.assert_array_equal(b["instance_transforms"][:,:,:3],
                                      a["instance_transforms"][:,:,:3])
        np.testing.assert_array_equal(a["instance_transforms"][[0,1,3,4]],
                                      b["instance_transforms"][[0,1,3,4]])
        self.assertEqual(scene.records(b, mb, offset=4, limit=1)["next"], None)
        self.assertEqual(scene.records(b, mb, offset=1, limit=2)["next"], 3)
        self.assertEqual(scene.records(b, mb, offset=5)["instances"], [])

    def test_exact_reconstruction_cardinal_gimbal_and_shear(self):
        src = mixed()
        for y in (-90.,0.,90.,180.):
            for x in (-61., 0., 52.34):
                src["instances"].append({"mesh_id":"seat","rot":[x,y,75.8],"scale":[.86,3.51,-1.]})
        src["instances"].append({"mesh_id":"seat","matrix":[[1.,.7,0.,-0.],[0,1,0,2],[0,0,1,3]]})
        a, md = scene.compile_scene(src)
        record = scene.extract_scene(a, md)
        self.assertIn("matrix", record["instances"][-1])
        b, mb = scene.compile_scene(json.loads(json.dumps(record)))
        for key in a:
            self.assertEqual(a[key].tobytes(), b[key].tobytes())
        self.assertEqual(md, mb)
        i = len(src["instances"])-1
        shifted, _ = scene.edit_instance(a, md, i, {"pos":[1,2,3]})
        np.testing.assert_array_equal(shifted["instance_transforms"][i,:,3], [1,2,3])
        with self.assertRaises(ValueError):
            scene.edit_instance(a,md,i,{"rot":[1,2,3]})

    def test_reject_invalid_rows_and_identifiers(self):
        for entry in ({"mesh_id":"missing"}, {"mesh_id":True}, {"pos":[0,False,0]},
                      {"pos":[0,float("nan"),0]}, {"rot":[0]}, {"scale":[0,1,1]},
                      {"scale":[1,-1e-13,1]}, {"surprise":0}, {"matrix":[[0]*4]*3}):
            src = scene.street(1)
            src["instances"][0].update(entry)
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                scene.compile_scene(src)
        for change in ({"instances":[]}, {"meshes":[]}, {"meshes":{}}, {"schema":"other"},
                       {"unknown":1}, {"labels":"street"}, {"meshes":{"bad id":{}}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                scene.compile_scene({**scene.street(1),**change})
        for count in (True,0,-1,scene.MAX_SOURCE_INSTANCES+1):
            with self.assertRaises(ValueError):
                scene.street(count)

    def test_reject_stale_or_enriched_edits(self):
        a, md = scene.compile_scene(scene.street(2))
        with self.assertRaises(ValueError):
            scene.edit_instance(a,md,-1,{"pos":[1,2,3]})
        for patch in ({}, {"mesh_id":"other"}, {"rot":"0"}, {"matrix":[[0]*4]*3}):
            with self.assertRaises(ValueError):
                scene.edit_instance(a,md,0,patch)
        with self.assertRaises(ValueError):
            scene.edit_asset(a,md,"trash_bin","unknown",{"color":"#FF0000"})
        enriched = {**a,"face_labels":np.zeros(320,"u1")}
        with self.assertRaises(ValueError):
            scene.replace_asset(enriched,md,"trash_bin",recipe.read_recipe())
        with self.assertRaises(ValueError):
            scene.edit_instance(a,{**md,"comment":"test"},0,{"pos":[3,1,0]})
        altered = copy.deepcopy(md)
        altered["scene_recipe"]["meshes"]["trash_bin"]["parts"][0]["at"]=[2,3,4]
        with self.assertRaises(ValueError):
            scene.extract_scene(a,altered)
        a["positions"][0,0] += 0.1
        with self.assertRaises(ValueError):
            scene.validate_recipe(a,md)

    def test_reject_duplicate_keys_and_non_scene_json(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"scene.json"
            for text in ('{"meshes": {"m":{}, "m":{}}}',"[]","{}","not json"):
                path.write_text(text,encoding="utf-8")
                with self.assertRaises(ValueError):
                    scene.read_scene(path)


class SceneCliTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.a = self.root/"улица.mten"

    def invoke(self, *argv, ok=True):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = cli.main([str(v) for v in argv])
        self.assertEqual(status, 0 if ok else 2, err.getvalue())
        if ok:
            self.assertEqual(err.getvalue(), "")
            return json.loads(out.getvalue())
        self.assertEqual(out.getvalue(),"")
        self.assertNotIn("Traceback",err.getvalue())

    def test_cli_source_edit_rebuild_page(self):
        built = self.invoke("demo",self.a,"--scene","--count",12,"--compact")
        self.assertEqual(built["instances"],12)
        self.assertEqual(self.invoke("validate",self.a)["unique_meshes"],1)
        self.assertEqual(self.invoke("info",self.a)["bounds_space"],"mesh_local")
        self.assertEqual(self.invoke("parts",self.a)["meshes"][0]["id"],"trash_bin")
        self.assertEqual(self.invoke("instances",self.a,"--offset",11)["instances"][0]["index"],11)
        b, c = self.root/"b.mten",self.root/"c.mten"
        self.invoke("edit",self.a,b,"--mesh","trash_bin","--part","lid","--set",'{"color":"#FF3200"}')
        part = self.invoke("parts",b,"--mesh","trash_bin","--part","lid")
        self.assertEqual(part["declaration"]["color"],"#FF3200")
        self.invoke("edit",b,c,"--instance",1,"--set",'{"pos":[2,3,4]}')
        self.assertEqual(self.invoke("instances",c)["instances"][1]["pos"],[2,3,4])
        src = self.root/"s.json"
        self.invoke("source",c,src)
        self.invoke("build",src,b,"--force")
        self.assertEqual(b.read_bytes(),c.read_bytes())
        self.invoke("source",c,src,"--mesh","trash_bin","--force")
        self.assertEqual(json.loads(src.read_text())["schema"],"mten.recipe/1")
        self.invoke("edit",c,b,"--mesh","trash_bin","--replace",ROOT/"examples/seat.json","--force")
        self.assertEqual(self.invoke("info",b)["instances"],12)
        self.assertEqual(self.invoke("info",b)["vertices"],196)

    def test_cli_expand_sample_and_limits(self):
        self.invoke("demo",self.a,"--scene","--count",100)
        out = self.root/"flat.mten"
        self.invoke("flatten",self.a,out,"--geometry-only","--max-mib",1,ok=False)
        self.assertFalse(out.exists())
        result = self.invoke("flatten",self.a,out,"--geometry-only")
        self.assertEqual(result["vertices"],42400)
        self.assertIn("scene",result["omitted_metadata"])
        self.assertEqual(self.invoke("validate",out)["triangles"],32000)
        self.assertNotIn("instances",self.invoke("info",out))
        self.invoke("validate",out,"--max-mib",1,ok=False)
        self.invoke("validate",self.a,"--max-mib",0,ok=False)
        self.assertTrue(self.invoke("validate",self.a,"--max-mib",1)["valid"])
        sample = self.root/"sample.npy"
        self.invoke("sample",self.a,sample,"--count",512)
        self.assertGreater(np.ptp(np.load(sample)[:,2]),70)
        self.assertGreater(self.invoke("sketch",self.a)["bounds"][1][2],45)
        self.invoke("instances",out,ok=False)

    def test_glb_auto_scene_and_explicit_flat(self):
        self.invoke("demo",self.a,"--scene","--compact")
        restored = self.root/"restored.mten"
        for option in ("--nodes","--gpu-instancing"):
            with self.subTest(mode=option):
                path = self.root/(option+".glb")
                self.invoke("unpack",self.a,path,option)
                self.invoke("pack",path,restored,"--compact","--force")
                self.assertEqual(self.invoke("validate",restored)["instances"],12)
                self.assertEqual(self.invoke("source",restored,self.root/"output.json","--force")["meshes"],1)
                if option=="--nodes":
                    self.assertEqual(self.a.read_bytes(),restored.read_bytes())
                    flat=self.invoke("pack",path,restored,"--flat","--force")
                    self.assertEqual(flat["vertices"],424*12)
                    self.assertNotIn("instances",flat)

    def test_cli_guards_bad_targets(self):
        self.invoke("demo",self.a,"--scene")
        bad=self.root/"bad"
        for params in (("--mesh","bad","--part","lid","--set","{}"),
                       ("--instance",55,"--set",'{"pos":[1,2,3]}'),
                       ("--instance",1,"--part","lid","--set","{}"),
                       ("--replace",ROOT/"examples/seat.json"),
                       ("--set",'{"pos":[1,2,3]}')):
            self.invoke("edit",self.a,bad,*params,ok=False)
            self.assertFalse(bad.exists())
        self.invoke("edit",self.a,self.a,"--force","--mesh","trash_bin","--replace",self.a,ok=False)
        src=self.root/"preset.json"
        src.write_bytes((ROOT/"examples/seat.json").read_bytes())
        before=src.read_bytes()
        self.invoke("edit",self.a,src,"--force","--mesh","trash_bin","--replace",src,ok=False)
        self.assertEqual(before,src.read_bytes())
        self.invoke("instances",self.a,"--limit",257,ok=False)
        self.invoke("instances",self.a,"--offset",-1,ok=False)


if __name__ == "__main__":
    unittest.main()
