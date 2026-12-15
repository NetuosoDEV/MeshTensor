#!/usr/bin/env python3
"""Rebuild a scene report from raw samples and check its local source fingerprints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __package__:
    from . import scene_ab as ab
else:
    import scene_ab as ab


def verify(directory, *, public=False):
    report = json.loads((directory / "results.json").read_text("utf-8"))
    ensure = ab.ensure
    expected = ab.environment()
    for key in ("version", "source_sha256"):
        ensure(report["environment"][key] == expected[key], f"different source: {key}")
    ensure(ab.render(report) == (directory / "RESULTS.md").read_text("utf-8"),
           "table differs from raw samples")
    params = report["parameters"]
    labels = set(ab.LABELS)
    ensure(len(report["cases"]) > 0 and report["cases"][0]["name"] == "street", "missing street")
    if public:
        ensure([c["name"] for c in report["cases"]] ==
               ["street", "triangle", "terrain", "permuted", "spheres"], "wrong public fixtures")
        ensure(report["cases"][-1]["glb_sha256"] == ab.SPHERES_SHA, "different Khronos asset")
        ensure(params == dict(warmups=3, repetitions=21, order_seed=ab.SEED, bins=1000,
                              numeric_tolerance=ab.TOL), "unexpected run parameters")
        for c in report["cases"]:
            expected_omissions = ["non-mesh nodes (transforms baked)"] if c["name"] == "spheres" else []
            ensure(c["round_trip"]["flat_omissions"] == expected_omissions and
                   not c["round_trip"]["scene_omissions"], "unexpected source omission")
    samples = 0
    for case in report["cases"]:
        r = case["references"]
        mats, refs = r["transform_bytes"], r["reference_bytes"]
        ensure(r["instances"] == sum(r["per_mesh"]) and refs == 4*r["instances"]
               and mats == 48*r["instances"],
               "instance/transform totals differ")
        ensure(r["meshes"] == len(r["per_mesh"]) == r["source_accessor_groups"], "duplicate meshes")
        ensure(case["batch_bytes"] ==
               case["world_vertices"] * 12 + case["world_triangles"] * 24 + 32, "wrong batch bytes")
        formats = case["formats"]
        ensure(set(formats) == labels, "missing variant")
        for field_group in ("flat_fields", "scene_fields"):
            for spec in case[field_group].values():
                ensure(int(np.prod(spec["shape"])) * np.dtype(spec["dtype"]).itemsize ==
                       spec["nbytes"], "wrong column bytes")
        for key, fmt in formats.items():
            fields = case["scene_fields" if "scene" in key else "flat_fields"]
            ensure(sum(f["nbytes"] for f in fields.values()) == fmt["all_bytes"], "payload sum")
            ensure(0 < fmt["geometry_bytes"] <= fmt["all_bytes"], "geometry footprint")
            timing = fmt["samples_ns"]
            ensure(set(timing) == set(ab.MODES), "missing workload")
            for times in timing.values():
                ensure(len(times) == params["repetitions"] and
                       all(type(t) is int and t > 0 for t in times), "missing or invalid samples")
                samples += len(times)
            if key.startswith("glb_"):
                ensure(fmt["sha256"] == case["glb_sha256"] and
                       fmt["bytes"] == formats["glb_flat"]["bytes"], "controls received different GLBs")
            else:
                ensure(set(fmt["stored"]) == set(fields) and
                       sum(fmt["stored"].values()) < fmt["bytes"], "wrong stored columns")
        for compression, tag in (("none", "raw"), ("zlib", "zlib")):
            profile = formats[case["auto"] + "_" + tag]
            ensure(case["auto_hashes"][compression] == profile["sha256"],
                   "auto did not preserve the selected profile")
        if case["name"] == "spheres":
            ensure(r["meshes"] == 5 and sorted(r["per_mesh"]) == [1, 1, 1, 1, 98] and
                   case["auto"] == "scene", "unexpected Khronos placement counts")
        if case["name"] in ab.support.SYNTHETIC:
            ensure(r["meshes"] == r["instances"] == 1 and case["auto"] == "flat",
                   "synthetic mesh did not retain flat storage")
        if case["name"] == "street":
            edit = case["edit"]
            n = params["bins"]
            ensure(r["meshes"] == 1 and edit["instances_changed"] == n == r["instances"]
                   and case["auto"] == "scene",
                   "not all street instances were updated")
            ensure(edit["world_vertices_changed"] == edit["stored_vertices_changed"] * n == 24*n and
                   edit["positions_indices_transforms_unchanged"], "edit affected other fields")
    return len(report["cases"]), len(labels), samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--public", action="store_true", help="Require the published fixtures and parameters")
    args = parser.parse_args()
    result = verify(args.directory, public=args.public)
    print("OK: %d cases, %d paths, %d timing samples" % result)
