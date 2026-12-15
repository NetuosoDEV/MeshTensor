#!/usr/bin/env python3
"""MeshTensor A/B: native scene storage versus flattened model input on CPU.

Generate the built-in examples offline. --spheres accepts a local, pinned
Khronos GLB. Compare the flat and scene profiles of the same SDK version.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import struct
import sys
import tempfile
import time

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from meshtensor import __version__, codec, glb, ml, recipe, scene
if __package__:
    from . import run as support
else:
    import run as support

ROOT = support.ROOT
sha, ensure, canonical = support.sha, support.ensure, support.canonical
digest_arrays, touch = support.digest_arrays, support.touch
SPHERES_SHA = "5e677f260ec0f366967a6e9545de2f3dab2a160e307b9bcb9d050cd2028f63f8"
GEOM = ("positions", "indices")
ATTRS = ("normals", "colors", "uv", "tangents")
REFS = ("instance_mesh_ids", "instance_transforms")
MODES = ("read_all", "read_geometry", "batch_only", "file_to_batch")
TOL = dict(atol=2e-6, rtol=1e-6)
SEED = 3151


def environment():
    info = support.environment()
    files = [Path(__file__).resolve(), ROOT / "benchmarks" / "audit.py",
             ROOT / "meshtensor" / "trash_bin.json"]
    files += [p for p in (ROOT / "meshtensor").glob("*.py")
              if p.stem not in ("__main__", "cli", "sketch")]
    info["source_sha256"].update({p.relative_to(ROOT).as_posix(): sha(p.read_bytes())
                                  for p in files})
    info["version"] = __version__
    return info


def check_arrays(a, ref, label, *, floating=()):
    """Index order, untransformed attributes and resources must be exact."""
    ensure(set(a) == set(ref), f"{label}: array names differ")
    err = {}
    for k, actual in a.items():
        target = ref[k]
        ensure(actual.shape == target.shape and actual.dtype == target.dtype,
               f"{label}: {k} shape or dtype differs")
        if k in floating:
            np.testing.assert_allclose(actual, target, equal_nan=False,
                                       err_msg=f"{label}: {k}", **TOL)
            err[k] = float(np.max(np.abs(actual - target), initial=0))
        else:
            ensure(support.raw_view(actual) == support.raw_view(target), f"{label}: {k} differs")
    return err


def xyz_bounds(a):
    return [[float(fn(c)) for c in a.T] for fn in (np.min, np.max)]


def placement(doc):
    """Independent traversal of TRS/matrix transforms in the original GLB."""
    pending = [(i, np.eye(4)) for i in reversed(doc["scenes"][doc.get("scene", 0)]["nodes"])]
    worlds, signatures, seen = [], [], set()
    while pending:
        i, parent = pending.pop()
        ensure(i not in seen, "repeated or cyclic node")
        seen.add(i)
        node = doc["nodes"][i]
        if "matrix" in node:
            local = np.array(node["matrix"], dtype="f8").reshape(4, 4, order="F")
        else:
            local = np.eye(4)
            q = np.array(node.get("rotation", [0, 0, 0, 1]), dtype="f8")
            x, y, z, w = q / np.linalg.norm(q)
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            rotation = np.eye(3) + 2*w*skew + 2*skew @ skew
            local[:3, :3] = rotation @ np.diag(node.get("scale", [1, 1, 1]))
            local[:3, 3] = node.get("translation", [0, 0, 0])
        world = parent @ local
        pending.extend((j, world) for j in reversed(node.get("children", [])))
        if "mesh" in node:
            worlds.append(world[:3])
            prims = doc["meshes"][node["mesh"]]["primitives"]
            signatures.append(canonical([(p["attributes"], p.get("indices")) for p in prims]))
    return np.asarray(worlds), signatures


def inspect_refs(doc, a, meta):
    meshes = meta["scene"]["meshes"]
    refs, transforms = (a[k] for k in REFS)
    world, signatures = placement(doc)
    ensure(len(world) == len(refs) and transforms.shape == world.shape, "instance count changed")
    np.testing.assert_allclose(transforms, world, **TOL)
    counts = np.bincount(refs, minlength=len(meshes))
    ensure(len(counts) == len(meshes) and np.all(counts > 0), "missing or unused mesh")
    seen = {}
    for sig, ref in zip(signatures, refs):
        ensure(seen.setdefault(sig, int(ref)) == ref, "repeated accessors were duplicated")
    ensure(len(seen) == len(meshes), "unexpected merging of different accessor groups")
    for k, name in (("vertex_count", "positions"), ("face_count", "indices")):
        ensure(sum(m[k] for m in meshes) == len(a[name]), f"bad unique span for {name}")
    return {
        "meshes": len(meshes), "instances": len(refs), "per_mesh": counts.tolist(),
        "source_accessor_groups": len(seen), "stored_vertices": len(a["positions"]),
        "stored_triangles": len(a["indices"]), "transform_bytes": transforms.nbytes,
        "reference_bytes": refs.nbytes, "binding_bytes": getattr(a.get("instance_binding_ids"), "nbytes", 0),
        "matrix_max_abs_error": float(np.max(np.abs(world - transforms))),
        "unique_bounds": xyz_bounds(a["positions"]),
    }


def edit_lids(directory, arrays, metadata, count):
    """Edit the shared recipe once, persist it and check every world-space copy."""
    original_hash = digest_arrays(arrays), sha(canonical(metadata))
    edited, md = scene.edit_asset(arrays, metadata, "trash_bin", "lid", {"color": "#FA0088"})
    ensure(original_hash == (digest_arrays(arrays), sha(canonical(metadata))), "input mutated")
    check_arrays({k: v for k, v in edited.items() if k != "colors"},
                 {k: v for k, v in arrays.items() if k != "colors"}, "non-colour fields")
    local = np.any(edited["colors"] != arrays["colors"], axis=1)
    _, prototype = recipe.compile_recipe(metadata["scene_recipe"]["meshes"]["trash_bin"])
    lid = next(p for p in prototype["parts"] if p["id"] == "lid")
    expected_mask = np.zeros(len(local), dtype=bool)
    start = lid["vertex_start"]
    expected_mask[start:start + lid["vertex_count"]] = True
    np.testing.assert_array_equal(local, expected_mask)
    ensure(local.sum() == 24, "expected exactly one box lid with 24 vertices")
    # Independent sRGB -> linear RGB for the requested #FA0088.
    rgba = [((250 / 255 + .055) / 1.055) ** 2.4, 0, ((136 / 255 + .055) / 1.055) ** 2.4, 1]
    np.testing.assert_allclose(edited["colors"][local], np.tile(rgba, (24, 1)), atol=1e-7)
    file = directory / "edited.mten"
    codec.write(file, edited, md, compression="zlib")
    codec.validate(file)
    stored, reread = codec.read(file)
    check_arrays(stored, edited, "edited storage")
    ensure(canonical(md) == canonical(reread), "edited metadata changed")
    before = ml.flatten_scene(arrays, metadata, attributes=("colors",))
    after = ml.load_scene(file, flatten=True, attributes=("colors",))
    for key in ("positions", "indices", "vertex_ptr", "face_ptr"):
        ensure(np.array_equal(before[key], after[key]), f"edit changed {key}")
    changed = np.any(after["colors"] != before["colors"], axis=1)
    ensure(len(after["vertex_ptr"]) == count + 1, "wrong object count")
    np.testing.assert_array_equal(changed, np.tile(local, count))
    np.testing.assert_array_equal(after["colors"][changed],
                                  np.tile(edited["colors"][local], (count, 1)))
    return {"instances_changed": count, "stored_vertices_changed": int(local.sum()),
            "world_vertices_changed": int(changed.sum()), "positions_indices_transforms_unchanged": True}


def as_batch(world):
    """A single graph = the entire file. Keep dtype and order, collapse only pointers."""
    return {"positions": world["positions"], "indices": world["indices"],
            "vertex_ptr": world["vertex_ptr"][[0, -1]], "face_ptr": world["face_ptr"][[0, -1]]}


class Reader:
    """Use only public loading paths in the timed section."""

    def __init__(self, path, is_scene, staged):
        self.path, self.is_scene = path, is_scene
        self.glb = path.suffix == ".glb"
        self.staged = staged

    def read(self, geometry=False):
        if self.glb:
            bridge = glb.read_glb_scene if self.is_scene else glb.read_glb
            return bridge(self.path, geometry_only=geometry)
        if geometry:
            method = ml.load_scene if self.is_scene else ml.load_mesh
            return method(self.path), None
        return codec.read(self.path)

    def batch(self, in_memory=False):
        if self.is_scene and not self.glb and not in_memory:
            return as_batch(ml.load_scene(self.path, flatten=True))
        arrays, metadata = self.staged if in_memory else self.read(geometry=True)
        if self.is_scene:
            return as_batch(ml.flatten_scene(arrays, metadata))
        return ml.pack_batch([arrays])

    def core(self, arrays):
        columns = GEOM
        if self.is_scene:
            columns += REFS
            if "instance_binding_ids" in arrays:
                columns += ("instance_binding_ids",)
        return {k: arrays[k] for k in columns}

    def measure(self, mode):
        if mode == "read_all":
            return touch(self.read()[0])
        if mode == "read_geometry":
            arrays = self.read(geometry=True)[0]
            return touch(self.core(arrays))
        return touch(self.batch(in_memory=mode == "batch_only"))


def round_trip(directory, compact, flat):
    repacked = directory / "again.glb"
    glb.write_glb_scene(repacked, *compact)
    decoded, scene_md = glb.read_glb_scene(repacked)
    check_arrays(decoded, compact[0], "scene GLB re-import", floating=("instance_transforms",))
    ensure(canonical(scene_md) == canonical(compact[1]), "changed scene metadata on GLB re-import")
    result, meta = glb.read_glb(repacked)
    err = check_arrays(result, flat[0], "scene GLB export",
                       floating=("positions", "normals", "tangents"))
    original = flat[1]["glb"]
    after = meta["glb"]
    keys = ("nodes", "primitives", "images", "materials", "textures", "samplers",
            "extensionsUsed", "extensionsRequired", "extras", "scene_name", "scene_extras",
            "asset_copyright", "asset_extras")
    for key in keys:
        ensure(canonical(after.get(key)) == canonical(original.get(key)),
               f"changed GLB section: {key}")
    return {"max_abs_error": err, "source_materials": len(original.get("materials", [])),
            "source_images": len(original.get("images", [])), "primitive_spans": len(original["primitives"]),
            "compared_keys": list(keys), "flat_omissions": original.get("omitted", []),
            "scene_omissions": compact[1]["glb_scene"].get("omitted", [])}


def street_source(directory, path, count):
    """Standard glTF 2.0, one shared mesh. No MTEN extras or GPU extensions."""
    a, m = scene.compile_scene(scene.street(count=count))
    result = {"edit": edit_lids(directory, a, m, count)}
    for mode in ("none", "zlib"):
        draft = directory / f"author_{mode}.mten"
        codec.write(draft, a, m, compression=mode)
        stored, meta = codec.read(draft)
        check_arrays(stored, a, "authored street")
        ensure(canonical(meta) == canonical(m), "lost scene recipe")
        scene.validate_recipe(stored, meta)
        result.setdefault("authoring_bytes", {})[mode] = draft.stat().st_size
    for gpu, key in ((False, "glb_nodes"), (True, "glb_gpu")):
        control = directory / f"{key}.glb"
        glb.write_glb_scene(control, a, m, gpu_instancing=gpu)
        restored, restored_md = glb.read_glb_scene(control)
        check_arrays(restored, a, "authored GLB", floating=("instance_transforms",))
        ensure(canonical(restored_md) == canonical(m), "authored GLB metadata changed")
        result["authoring_bytes"][key] = control.stat().st_size
        result["authoring_bytes"][key + "_gzip6"] = len(
            gzip.compress(control.read_bytes(), compresslevel=6, mtime=0))
    # Construct the GLB independently of the scene reader/writer. Both
    # profiles must see the same source, not a serialized authoring recipe.
    prototype = {k: a[k] for k in (*GEOM, "colors", "normals")}
    glb.write_glb(path, prototype)
    doc, size = support.glb_header(path)
    binary_chunk = path.read_bytes()[20 + size:]
    doc["scenes"][0]["nodes"] = list(range(count))
    matrices = np.tile(np.eye(4), (count, 1, 1))
    matrices[:, :3, :] = a["instance_transforms"]
    doc["nodes"] = [{"mesh": 0, "matrix": t.T.ravel().tolist()} for t in matrices]
    data = canonical(doc)
    data += b" " * (-len(data) % 4)
    length = 20 + len(data) + len(binary_chunk)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, length, len(data), b"JSON") +
                     data + binary_chunk)
    return result


def stage(directory, name, asset, count):
    source = directory / (name + ".glb")
    case = {"name": name, "formats": {}}
    if name == "street":
        case.update(street_source(directory, source, count))
    elif name in support.SYNTHETIC:
        generated = support.synthetic(name)
        glb.write_glb(source, generated)
    else:
        ensure(asset.stat().st_size <= 512 << 20, "oversized GLB")
        shutil.copyfile(asset, source)
        if name == "spheres":
            ensure(sha(source.read_bytes()) == SPHERES_SHA, "unexpected Khronos GLB digest")
    flat = glb.read_glb(source)
    if name in support.SYNTHETIC:
        check_arrays(flat[0], generated, "synthetic GLB conversion")
    compact = glb.read_glb_scene(source)
    doc, header_size = support.glb_header(source)
    payload = source.read_bytes()
    extras = doc.get("extras")
    ensure(not (isinstance(extras, dict) and "meshtensor_scene" in extras) and
           "EXT_mesh_gpu_instancing" not in doc.get("extensionsUsed", []),
           "A/B needs an ordinary GLB without SDK scene markers or GPU instancing")
    case["glb_sha256"] = sha(payload)
    wrapped = gzip.compress(payload, compresslevel=6, mtime=0)
    ensure(gzip.decompress(wrapped) == payload, "gzip round trip failed")
    case["gzip6_bytes"] = len(wrapped)
    del wrapped
    case["image_bytes"] = support.check_appearance(payload, header_size, doc, flat[1]["glb"], flat[0])
    del payload
    case["references"] = inspect_refs(doc, *compact)
    case["round_trip"] = round_trip(directory, compact, flat)
    case["world_bounds"] = xyz_bounds(flat[0]["positions"])
    case["flat_fields"] = digest_arrays(flat[0])
    case["scene_fields"] = digest_arrays(compact[0])
    case["flat_meta_sha256"] = sha(canonical(flat[1]))
    case["scene_meta_sha256"] = sha(canonical(compact[1]))
    case["world_vertices"], case["world_triangles"] = (len(flat[0][k]) for k in GEOM)
    refs = case["references"]
    if name == "street":
        ensure(refs["meshes"] == 1 and refs["instances"] == count, "street not shared")
    auto = glb.read_glb_auto(source)
    native = "scene" if "scene" in auto[1] else "flat"
    case["auto"] = native
    expected = compact if native == "scene" else flat
    check_arrays(auto[0], expected[0], "auto mode")
    ensure(canonical(auto[1]) == canonical(expected[1]), "auto metadata differs")
    if sum("mesh" in node for node in doc["nodes"]) == 1:
        ensure(native == "flat", "extra scene columns on a single mesh")
    ensure(refs["instances"] <= refs["meshes"] or native == "scene", "auto expanded shared mesh")
    for compression in ("none", "zlib"):
        path = directory / f"auto_{compression}.mten"
        codec.write(path, *auto, compression=compression)
        case.setdefault("auto_hashes", {})[compression] = sha(path.read_bytes())
    del auto
    attrs = tuple(k for k in ATTRS if k in flat[0])
    expanded = ml.flatten_scene(*compact, attributes=attrs)
    target = ml.pack_batch([flat[0]], attributes=attrs)
    case["ml_errors"] = check_arrays({k: expanded[k] for k in GEOM + attrs},
                                     {k: target[k] for k in GEOM + attrs},
                                     "world mesh", floating=("positions", "normals", "tangents"))
    np.testing.assert_allclose(xyz_bounds(expanded["positions"]), case["world_bounds"], **TOL)
    mesh_ids = compact[0]["instance_mesh_ids"]
    for ptr, key in (("vertex_ptr", "vertex_count"), ("face_ptr", "face_count")):
        spans = compact[1]["scene"]["meshes"]
        expected = np.cumsum([0] + [spans[int(i)][key] for i in mesh_ids], dtype="i8")
        np.testing.assert_array_equal(expanded[ptr], expected)
    batches = {False: {k: target[k] for k in (*GEOM, "vertex_ptr", "face_ptr")}, True: as_batch(expanded)}
    del target, expanded
    case["batch_bytes"] = sum(a.nbytes for a in batches[False].values())
    readers, checks = {}, {}
    readers["glb_flat"] = Reader(source, False, flat)
    readers["glb_scene"] = Reader(source, True, compact)
    for profile, data in (("flat", flat), ("scene", compact)):
        for mode in ("raw", "zlib"):
            kind = profile + "_" + mode
            path = directory / (kind + ".mten")
            codec.write(path, *data, compression="none" if mode == "raw" else "zlib")
            codec.validate(path)
            readers[kind] = Reader(path, profile == "scene", compact if profile == "scene" else flat)
    for kind, reader in readers.items():
        a, meta = reader.read()
        ref, md = reader.staged
        check_arrays(a, ref, f"{kind}: native data")
        ensure(canonical(meta) == canonical(md), f"{kind}: metadata differs")
        core = reader.core(a)
        partial = reader.read(geometry=True)[0]
        check_arrays(reader.core(partial), core, f"{kind}: selective read")
        if reader.is_scene and not reader.glb and attrs:
            loaded = ml.load_scene(reader.path, flatten=True, attributes=attrs)
            check_arrays({k: loaded[k] for k in GEOM + attrs},
                         {k: flat[0][k].astype("i8", copy=False) if k == "indices"
                          else flat[0][k] for k in GEOM + attrs},
                         f"{kind}: expanded attributes", floating=("positions", "normals", "tangents"))
            del loaded
        batch = reader.batch()
        check_arrays(batch, batches[reader.is_scene], f"{kind}: batch")
        check_arrays(reader.batch(in_memory=True), batch, f"{kind}: RAM-to-batch")
        entry = {"bytes": reader.path.stat().st_size, "sha256": sha(reader.path.read_bytes()),
                 "all_bytes": sum(v.nbytes for v in a.values()),
                 "geometry_bytes": sum(v.nbytes for v in core.values()),
                 "samples_ns": {m: [] for m in MODES}}
        if not reader.glb:
            manifest = codec.inspect(reader.path)
            entry["stored"] = {k: v["stored_nbytes"] for k, v in manifest["arrays"].items()}
            entry["summary_bytes"] = len(canonical(ml.inspect_summary(reader.path)))
            ensure(manifest["summary"]["bounds"] == xyz_bounds(a["positions"]), "stored bounds differ")
        crc = touch(batch)
        checks[kind] = dict(read_all=touch(a), read_geometry=touch(core), batch_only=crc, file_to_batch=crc)
        case["formats"][kind] = entry
    for mode, key in (("raw", "none"), ("zlib", "zlib")):
        ensure(case["auto_hashes"][key] == case["formats"][native + "_" + mode]["sha256"],
               "auto did not produce an identical file to the selected profile")
    return case, readers, checks


def time_case(case, readers, checks, warmups, repetitions):
    jobs = [(k, mode) for k in readers for mode in MODES]
    rng = random.Random(SEED)
    gc.collect()
    for i in range(warmups + repetitions):
        rng.shuffle(jobs)
        for key, mode in jobs:
            reader = readers[key]
            t0 = time.perf_counter_ns()
            crc = reader.measure(mode)
            elapsed = time.perf_counter_ns() - t0
            ensure(crc == checks[key][mode], f"{key}: unstable {mode} output")
            if i >= warmups:
                case["formats"][key]["samples_ns"][mode].append(elapsed)


LABELS = {
    "glb_flat": "GLB → flat", "glb_scene": "GLB → scene",
    "flat_raw": "MTEN flat raw", "flat_zlib": "MTEN flat zlib",
    "scene_raw": "MTEN scene raw", "scene_zlib": "MTEN scene zlib",
}


def render(report):
    p, host = report["parameters"], report["environment"]
    lines = [
        "# MeshTensor: file size and CPU timings", "",
        f"SDK {host['version']}, Python {host['python']}, NumPy {host['numpy']}, "
        f"zlib {host['zlib']}, {host['system']} {host['machine']}, {host['cpu']}. "
        f"Warm-ups: {p['warmups']}. Measured rounds per path: {p['repetitions']}. "
        "Median / p90 in milliseconds, warm filesystem cache. Sizes are in bytes.", "",
        "**File → batch** compares the same output: one world-space graph. "
        "The two read columns return different representations: scene reads leave instances unexpanded. "
        "Each column is timed independently and includes a CRC32 pass over output arrays. "
        "Do not add the columns. Gzip is a size control only.", "",
    ]
    for case in report["cases"]:
        refs = case["references"]
        fs = case["formats"]
        lines += [
            f"## {case['name']} · auto: {case['auto']}", "",
            f"Unique meshes: {refs['meshes']:,}. Placements: {refs['instances']:,}. "
            f"Unique vertices / triangles: {refs['stored_vertices']:,} / {refs['stored_triangles']:,}. "
            f"World vertices / triangles: {case['world_vertices']:,} / {case['world_triangles']:,}.", "",
            "| Path | Bytes | Read all | Read geometry | RAM → batch | File → batch |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for key, label in LABELS.items():
            item = fs[key]
            row = [label, f"{item['bytes']:,}"]
            row.extend(support.fmt_timing(item["samples_ns"][mode]) for mode in MODES)
            lines.append("| " + " | ".join(row) + " |")
        size = fs[case["auto"] + "_zlib"]["bytes"]
        lines += ["",
                  f"**MTEN auto, zlib** vs plain GLB: {support.percentage(size, fs['glb_flat']['bytes'])}. "
                  f"GLB + gzip-6: **{case['gzip6_bytes']:,} bytes** "
                  f"(MTEN vs gzip: {support.percentage(size, case['gzip6_bytes'])}).", "",
                  f"Scene arrays before compression: mesh references {refs['reference_bytes']:,} B, "
                  f"matrices {refs['transform_bytes']:,} B, bindings {refs['binding_bytes']:,} B. "
                  f"World batch: {case['batch_bytes']:,} B. Max absolute position error "
                  f"against flat GLB: {case['ml_errors']['positions']:.6g}.", ""]
        for profile in ("flat", "scene"):
            omitted = case["round_trip"][profile + "_omissions"]
            if omitted:
                lines += [f"Source omissions in {profile}: " + ", ".join(omitted) + ".", ""]
        if "edit" in case:
            change, sizes = case["edit"], case["authoring_bytes"]
            lines += [
                f"Separate control **with the editable recipe**: MTEN {sizes['none']:,} B raw, "
                f"{sizes['zlib']:,} B zlib. GLB with the same recipe: {sizes['glb_nodes']:,} B "
                f"using nodes ({sizes['glb_nodes_gzip6']:,} B gzipped), {sizes['glb_gpu']:,} B "
                f"with EXT_mesh_gpu_instancing ({sizes['glb_gpu_gzip6']:,} B gzipped).", "",
                f"One lid recolor, saved and reloaded: {change['stored_vertices_changed']} prototype vertices, "
                f"{change['world_vertices_changed']:,} world vertices across "
                f"{change['instances_changed']:,} instances. Geometry and transforms were unchanged.", ""]
    lines += ["[Raw samples](results.json) · See benchmarks/README.md for the protocol.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spheres", type=Path, help="Local Khronos MetalRoughSpheresNoTextures GLB")
    parser.add_argument("--asset", action="append", type=Path, default=[],
                        help="Additional static GLB (repeatable); use only inputs you can share")
    parser.add_argument("--out", type=Path, help="Write RESULTS.md and results.json here")
    parser.add_argument("--count", type=int, default=1_000, help="Street placements, 2..1000")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--quick", action="store_true", help="12 bins, 1 warmup and 3 repetitions")
    args = parser.parse_args()
    if args.quick:
        args.count, args.warmups, args.reps = 12, 1, 3
    if not 2 <= args.count <= 1_000 or min(args.warmups, args.reps) < 1:
        parser.error("count must be 2..1000, warmups and reps must be positive")
    if args.out and args.out.resolve() == ROOT / "benchmarks":
        parser.error("choose a separate --out directory to preserve the bundled report")
    report = {"environment": environment(), "parameters": {"warmups": args.warmups,
              "repetitions": args.reps, "order_seed": SEED, "bins": args.count,
              "numeric_tolerance": TOL}, "cases": []}
    jobs = [("street", None), ("triangle", None)]
    if not args.quick:
        jobs += [("terrain", None), ("permuted", None)]
    if args.spheres:
        jobs.append(("spheres", args.spheres))
    jobs += [(f"asset_{i}", file) for i, file in enumerate(args.asset, 1)]
    with tempfile.TemporaryDirectory(prefix="mesh-ab-") as folder:
        parent = Path(folder)
        for name, asset in jobs:
            print(f"{name}: staging and checking", file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(dir=parent) as tmp:
                case, readers, checks = stage(Path(tmp), name, asset, args.count)
                print(f"{name}: measuring", file=sys.stderr, flush=True)
                time_case(case, readers, checks, args.warmups, args.reps)
                report["cases"].append(case)
                del readers
    ensure(report["environment"] == environment(), "source changed during run; retry on a stable tree")
    md = render(report)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                          allow_nan=False) + "\n", encoding="utf-8")
        (args.out / "RESULTS.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

