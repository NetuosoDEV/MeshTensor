#!/usr/bin/env python3
"""Flat-profile control for the current SDK (independent of the scene comparison). No network or GPU needed.

From the repository root: python benchmarks/run.py [--asset local.glb] [--out DIR].
An explicit --out writes RESULTS.md and results.json; source assets never ship.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib

# Stabilize BLAS threading when run as a script. Do not modify an importer's env.
if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from meshtensor import codec, glb, ml  # noqa: E402

FORMATS = ("glb", "glb_gzip", "npz", "raw", "zlib")
LABELS = {"glb": "GLB", "glb_gzip": "GLB + gzip-6", "npz": "NPZ DEFLATE",
          "raw": "MTEN raw", "zlib": "MTEN zlib"}
ORDER_SEED = 1815
SYNTHETIC = ("triangle", "terrain", "permuted")
COMMON = ("header", "all", "batch")
TRUSTED = ("map_only", "trusted_all", "trusted_batch")


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ensure(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def raw_view(a):
    return memoryview(np.ascontiguousarray(a).reshape(-1)).cast("B")


def digest_arrays(arrays):
    return {name: {"shape": list(a.shape), "dtype": a.dtype.str, "nbytes": a.nbytes,
                   "sha256": sha(raw_view(a))}
            for name, a in sorted(arrays.items())}


def touch(arrays):
    """Read every byte of every field, including images. Not just the first page."""
    v = 0
    for key in sorted(arrays):
        v = zlib.crc32(raw_view(arrays[key]), v)
    return v


def synthetic(name):
    """Generate non-degenerate triangles; terrain/permuted have identical surface."""
    if name == "triangle":
        return {"positions": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4"),
                "indices": np.array([[0, 1, 2]], dtype="<u4")}
    if name not in ("terrain", "permuted"):
        raise ValueError(name)
    n = 257
    x, z = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    x, z = x.ravel(), z.ravel()
    y = 0.12 * np.sin(5 * x) * np.cos(6 * z)
    normal = np.column_stack((-0.60 * np.cos(5 * x) * np.cos(6 * z), np.ones_like(y),
                              0.72 * np.sin(5 * x) * np.sin(6 * z)))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    i = np.arange(n*n, dtype="<u4").reshape(n, n)[:-1, :-1].ravel()
    faces = np.column_stack((i, i+n, i+1, i+1, i+n, i+n+1)).reshape(-1, 3)
    arrays = {"positions": np.column_stack((x, y, z)).astype("<f4"),
              "normals": normal.astype("<f4"),
              "uv": np.column_stack(((x+1)*0.5, (z+1)*0.5)).astype("<f4")}
    if name == "permuted":
        # Same triangles and winding, no decimation. Stress locality assumptions.
        rng = np.random.Generator(np.random.PCG64(137))
        p = rng.permutation(n*n)
        inv = np.empty(n*n, dtype="<u4")
        inv[p] = np.arange(n*n, dtype="<u4")
        arrays = {key: a[p] for key, a in arrays.items()}
        shuffled = inv[faces[rng.permutation(len(faces))]]
        ensure(np.array_equal(p[inv[faces]], faces), "permutation is not invertible")
        faces = shuffled
    arrays["indices"] = faces.astype("<u4", copy=False)
    return arrays


def glb_header(path, wrapped=False):
    """Read GLB's JSON chunk only; full reader validated the staged file first."""
    with (gzip.open(path, "rb") if wrapped else path.open("rb")) as f:
        magic, version, total, size, tag = struct.unpack("<4sIII4s", f.read(20))
        ensure(magic == b"glTF" and version == 2 and tag == b"JSON" and
               0 < size <= min(64 << 20, total-20), "unexpected GLB header")
        doc = json.loads(f.read(size))
        return doc, size


def check_appearance(payload, header_size, doc, section, arrays):
    """Independently compare source material JSON and image bytes with the bridge."""
    for key in ("materials", "samplers", "textures", "extensionsUsed", "extensionsRequired"):
        ensure(canonical(section.get(key, [])) == canonical(doc.get(key, [])),
               f"altered appearance metadata: {key}")
    sources = doc.get("images", [])
    images = section.get("images", [])
    ensure(len(images) == len(sources), "image count mismatch")
    binary = memoryview(payload)[28 + header_size:]
    total = 0
    for src, dst in zip(sources, images):
        view = doc["bufferViews"][src["bufferView"]]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        ensure(src["mimeType"] == dst["mimeType"] and
               binary[start:end] == raw_view(arrays[dst["array"]]),
               "source image changed")
        total += end - start
    return total


def read_npz(path, *, geometry=False):
    with np.load(path, allow_pickle=False) as z:
        if geometry:
            return {name: z[name] for name in ("positions", "indices")}, None
        metadata = json.loads(z["_metadata"].tobytes())
        return {name: z[name] for name in z.files if name != "_metadata"}, metadata


def load(kind, path, *, geometry=False, trusted=False):
    if kind == "glb":
        return glb.read_glb(path, geometry_only=geometry)[0]
    if kind == "glb_gzip":
        return glb.loads_glb(gzip.decompress(path.read_bytes()), geometry_only=geometry)[0]
    if kind == "npz":
        return read_npz(path, geometry=geometry)[0]
    if geometry:
        return ml.load_mesh(path, attributes=(), mmap=True, verify=not trusted)
    return codec.read(path, mmap=True, verify=not trusted)[0]


def measure_action(kind, path, action):
    if action == "header":
        if kind in ("glb", "glb_gzip"):
            return len(glb_header(path, wrapped=kind == "glb_gzip")[0])
        if kind == "npz":
            with np.load(path, allow_pickle=False) as z:
                return len(json.loads(z["_metadata"].tobytes()))
        return len(codec.inspect(path)["arrays"])
    if action == "map_only":
        # No reading the data; descriptors only. Raw files from this run are trusted.
        tensors = load(kind, path, trusted=True)
        return sum(t.nbytes for t in tensors.values())
    use_batch = action in ("batch", "trusted_batch")
    a = load(kind, path, geometry=use_batch, trusted=action.startswith("trusted_"))
    if use_batch:
        a = ml.pack_batch([a])
    return touch(a)


def process_memory():
    # Linux per-exec peak; unlike ru_maxrss, unaffected by pre-exec parent high water.
    try:
        values = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                values[line.split(":")[0]] = int(line.split()[1])
        return values["VmRSS"], values["VmHWM"]
    except (OSError, KeyError, ValueError):
        return None, None


def fresh_worker(kind, path):
    gc.collect()
    baseline, pre_peak = process_memory()
    start = time.perf_counter_ns()
    arrays = load(kind, path)
    crc = touch(arrays)
    elapsed = time.perf_counter_ns() - start
    resident, peak = process_memory()
    return {"first_read_ns": elapsed, "before_kib": baseline, "before_peak_kib": pre_peak,
            "after_kib": resident, "peak_kib": peak, "crc32": crc}


def invoke_worker(kind, path, expected):
    out = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()),
                                   "--fresh-worker", kind, str(path)], text=True)
    result = json.loads(out)
    ensure(result.pop("crc32") == expected, "fresh worker returned different tensor bytes")
    return result


def stage(directory, name, source):
    """Build all variants from the same GLB and assert equality before timing."""
    src = directory / (name + ".glb")
    if source is None:
        original = synthetic(name)
        glb.write_glb(src, original)
    else:
        ensure(source.stat().st_size <= 512 << 20, "GLB exceeds bridge size limit")
        shutil.copyfile(source, src)
    arrays, metadata = glb.read_glb(src)  # default full profile, never geometry_only
    fields = digest_arrays(arrays)
    if source is None:
        ensure(fields == digest_arrays(original), "synthetic GLB changed array values")
    payload = src.read_bytes()
    doc, glb_header_size = glb_header(src)
    primitive_info = metadata.get("glb", {})
    detail = {
        "fixture": name, "vertices": len(arrays["positions"]),
        "triangles": len(arrays["indices"]), "fields": fields,
        "decoded_bytes": sum(a.nbytes for a in arrays.values()),
        "glb_sha256": sha(payload), "glb_json_bytes": glb_header_size,
        "glb_index_types": [doc["accessors"][p["indices"]]["componentType"]
                            for mesh in doc["meshes"] for p in mesh["primitives"]
                            if "indices" in p],
        "source_images": len(doc.get("images", [])),
        "source_image_bytes": check_appearance(payload, glb_header_size, doc, primitive_info, arrays),
        "source_materials": len(doc.get("materials", [])),
        "source_extensions": doc.get("extensionsUsed", []),
        "omitted_by_glb_bridge": primitive_info.get("omitted", []),
        "metadata_sha256": sha(canonical(metadata)),
        "formats": {},
    }
    generated = {"glb": src, "glb_gzip": directory / (name + ".glb.gz"),
                 "npz": directory / (name + ".npz"),
                 "raw": directory / (name + "-raw.mten"),
                 "zlib": directory / (name + "-packed.mten")}
    packed = gzip.compress(payload, compresslevel=6, mtime=0)
    generated["glb_gzip"].write_bytes(packed)
    ensure(gzip.decompress(packed) == payload, "gzip round trip did not match raw source")
    expected_bounds = [arrays["positions"].min(axis=0).tolist(),
                       arrays["positions"].max(axis=0).tolist()]
    detail["bounds"] = expected_bounds
    detail["all_crc32"] = touch(arrays)
    target = ml.pack_batch([arrays])
    detail["batch_bytes"] = sum(a.nbytes for a in target.values())
    detail["batch_crc32"] = touch(target)
    # Do not use just a checksum to certify semantic fidelity.
    target_hashes = digest_arrays(target)
    ensure(np.array_equal(target["positions"], arrays["positions"]) and
           np.array_equal(target["indices"], arrays["indices"]), "batch changed geometry")
    ensure(target["positions"].dtype == np.float32 and target["indices"].dtype == np.int64
           and target["vertex_ptr"].tolist() == [0, len(arrays["positions"])]
           and target["face_ptr"].tolist() == [0, len(arrays["indices"])],
           "unexpected batch layout")
    for kind, path in generated.items():
        entry = {"samples_ns": {key: [] for key in COMMON}, "fresh": []}
        if kind == "raw":
            entry["samples_ns"].update({key: [] for key in TRUSTED})
        if kind in ("raw", "zlib"):
            codec.write(path, arrays, metadata, compression="none" if kind == "raw" else "zlib")
            loaded, meta = codec.read(path)
            ensure(canonical(meta) == canonical(metadata), "metadata round trip mismatch")
            manifest = codec.inspect(path)
            entry["manifest_json_bytes"] = len(canonical(manifest))
            summary = ml.inspect_summary(path)
            ensure(all(summary[k] == detail[k] for k in ("vertices", "triangles", "bounds")),
                   "ML summary mismatch")
            entry["ml_summary_utf8_bytes"] = len(canonical(summary))
            entry["columns"] = {k: {"codec": d["codec"], "stored": d["stored_nbytes"]}
                                for k, d in manifest["arrays"].items()}
            entry["geometry_stored_bytes"] = sum(entry["columns"][k]["stored"]
                                                 for k in ("positions", "indices"))
            ensure(manifest["summary"]["bounds"] == expected_bounds, "bounds mismatch")
            ensure(digest_arrays(codec.read(path, mmap=False)[0]) == fields, "copy mode mismatch")
            if kind == "raw":
                mapped = load(kind, path, trusted=True)
                ensure(all(isinstance(a, np.memmap) for a in mapped.values() if a.size),
                       "raw tensors not memory mapped")
                ensure(digest_arrays(mapped) == fields, "trusted map mismatch")
        elif kind == "glb_gzip":
            loaded, meta = glb.loads_glb(gzip.decompress(path.read_bytes()))
            ensure(canonical(meta) == canonical(metadata), "gzip metadata mismatch")
        elif kind == "npz":
            ensure("_metadata" not in arrays and not any(a.dtype.hasobject for a in arrays.values()),
                   "NPZ control requires numeric arrays and a reserved _metadata name")
            np.savez_compressed(path, _metadata=np.frombuffer(canonical(metadata), dtype="u1"),
                                **arrays)
            loaded, meta = read_npz(path)
            ensure(canonical(meta) == canonical(metadata), "NPZ metadata mismatch")
        else:
            loaded = arrays
        ensure(digest_arrays(loaded) == fields, f"{kind}: field or bit pattern mismatch")
        selected = load(kind, path, geometry=True)
        ensure(digest_arrays(ml.pack_batch([selected])) == target_hashes,
               f"{kind}: model input batch mismatch")
        entry["bytes"] = path.stat().st_size
        entry["sha256"] = sha(path.read_bytes())
        detail["formats"][kind] = entry
    return detail, generated


def time_fixture(data, files, reps, warmups, fresh):
    jobs = [(kind, action) for kind, d in data["formats"].items()
            for action in d["samples_ns"]]
    rng = random.Random(ORDER_SEED)
    for i in range(warmups + reps):
        rng.shuffle(jobs)
        for kind, action in jobs:
            t0 = time.perf_counter_ns()
            result = measure_action(kind, files[kind], action)
            dt = time.perf_counter_ns() - t0
            if action in ("all", "trusted_all", "batch", "trusted_batch"):
                target = data["batch_crc32" if action.endswith("batch") else "all_crc32"]
                ensure(result == target, f"{kind} {action}: wrong bytes during measurement")
            if i >= warmups:
                data["formats"][kind]["samples_ns"][action].append(dt)
    order = list(files)
    for _ in range(fresh):
        rng.shuffle(order)
        for kind in order:
            data["formats"][kind]["fresh"].append(
                invoke_worker(kind, files[kind], data["all_crc32"]))


def ns_to_ms(values):
    return statistics.median(values) / 1_000_000


def quantile_ms(values, q):
    return float(np.quantile(values, q)) / 1_000_000


def fmt_timing(values):
    return f"{ns_to_ms(values):.3f} / {quantile_ms(values, 0.90):.3f}"


def percentage(a, b):
    delta = 100 * (a / b - 1)
    return f"{delta:+.3f}%" if 0 < abs(delta) < 0.05 else f"{delta:+.1f}%"


def render(rows):
    env = rows["environment"]
    params = rows["parameters"]
    text = [
        "# MeshTensor: flat CPU control", "",
        f"Python {env['python']}, NumPy {env['numpy']}, zlib {env['zlib']}, "
        f"{env['system']} {env['machine']}, {env['cpu']}. "
        f"{params['warmups']} warm-ups and {params['reps']} rounds. "
        "Median / p90 in milliseconds; file sizes in bytes. Warm filesystem cache.",
        "", "These numbers describe these Python implementations, not training or GPU performance.", "",
    ]
    for d in rows["cases"]:
        formats = d["formats"]
        text += [f"## {d['fixture']} · {d['vertices']:,} vertices, {d['triangles']:,} triangles", "",
                 "Columns: " + ", ".join(sorted(d["fields"])) + ". "
                 f"Materials: {d['source_materials']}, images: {d['source_images']}.", ""]
        if d["omitted_by_glb_bridge"]:
            text += ["The bridge omitted some source features. See the JSON for details.", ""]
        text += ["| Format | Bytes | Metadata | All arrays + CRC | Geometry → batch + CRC |",
                 "|:--|--:|--:|--:|--:|"]
        for kind in FORMATS:
            v = formats[kind]
            cells = [LABELS[kind], f"{v['bytes']:,}"] + [fmt_timing(v["samples_ns"][m]) for m in COMMON]
            text.append("| " + " | ".join(cells) + " |")
        z, raw = formats["zlib"], formats["raw"]
        text += ["",
                 f"MTEN raw vs GLB: {percentage(raw['bytes'], formats['glb']['bytes'])}. "
                 f"MTEN zlib vs GLB: {percentage(z['bytes'], formats['glb']['bytes'])}, "
                 f"vs GLB + gzip: {percentage(z['bytes'], formats['glb_gzip']['bytes'])}, "
                 f"vs NPZ: {percentage(z['bytes'], formats['npz']['bytes'])}.",
                 "",
                 f"MTEN zlib geometry payload (no header or padding): {z['geometry_stored_bytes']:,} B. "
                 f"World batch: {d['batch_bytes']:,} B.",
                 "",
                 "Trusted raw MTEN, **without payload verification**, medians: "
                 f"mmap only {ns_to_ms(raw['samples_ns']['map_only']):.3f} ms, "
                 f"all arrays + CRC {ns_to_ms(raw['samples_ns']['trusted_all']):.3f} ms, "
                 f"batch + CRC {ns_to_ms(raw['samples_ns']['trusted_batch']):.3f} ms.",
                 "",
                 f"GLB JSON chunk: {d['glb_json_bytes']:,} B. Raw manifest: "
                 f"{raw['manifest_json_bytes']:,} B. Raw summary: {raw['ml_summary_utf8_bytes']:,} B UTF-8. "
                 "Different information; no model quality inferred.", ""]
        if params["fresh"]:
            text += ["First read + CRC in a fresh process (medians):", "",
                     "| Format | ms | Initial RSS, MiB | Process peak RSS, MiB |",
                     "|:--|--:|--:|--:|"]
            for kind in FORMATS:
                v = formats[kind]
                def mem(k):
                    vals = [row[k] for row in v["fresh"] if row[k] is not None]
                    return f"{statistics.median(vals)/1024:.1f}" if vals else "n/a"
                first = ns_to_ms([f["first_read_ns"] for f in v["fresh"]])
                text.append(f"| {LABELS[kind]} | {first:.3f} | {mem('before_kib')} | {mem('peak_kib')} |")
            text.append("")
    text += ["## How to read these numbers", "",
             f"- Fresh processes per format and fixture: {params['fresh']}. "
             "Python starts afresh, disk caches do not. Imports and file preparation are not timed.",
             "- All arrays includes encoded image bytes; no decoding to pixels. CRC reads every output byte.",
             "- Batch = positions (f32), indices (i64), and two pointers per graph boundary. "
             "MTEN and NPZ request just positions and indices; GLB may also read other attributes.",
             "- Metadata = GLB JSON chunk, NPZ metadata or MTEN manifest with validation. "
             "A map-only open does not read or validate every tensor.",
             "- Method: benchmarks/README.md. [Raw samples](results.json).", ""]
    return "\n".join(text)


def environment():
    cpu = platform.processor() or "CPU not reported"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and ":" in line:
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"python": platform.python_version(), "numpy": str(np.__version__),
            "zlib": zlib.ZLIB_RUNTIME_VERSION, "machine": platform.machine(),
            "system": platform.system(), "cpu": cpu,
            "source_sha256": {name: sha((ROOT / name).read_bytes()) for name in
                              ("meshtensor/codec.py", "meshtensor/ml.py", "meshtensor/glb.py", "benchmarks/run.py")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, action="append", default=[],
                        help="Optional local GLB; repeatable. Assets are not copied to reports")
    parser.add_argument("--out", type=Path, help="Write results.json and RESULTS.md here")
    parser.add_argument("--reps", type=int, default=21)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--fresh", type=int, default=3, help="Fresh processes per format; 0 disables RSS")
    parser.add_argument("--quick", action="store_true", help="Smoke only: 3 reps, 1 warmup, no fresh processes")
    parser.add_argument("--fresh-worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fresh_worker:
        kind, path = args.fresh_worker
        ensure(kind in FORMATS, "unknown format")
        print(json.dumps(fresh_worker(kind, Path(path))))
        return
    if args.out and args.out.resolve() == ROOT / "benchmarks":
        parser.error("choose a separate --out directory; preserve the bundled scene report")
    if args.quick:
        args.reps, args.warmups, args.fresh = 3, 1, 0
    if min(args.reps, args.warmups) < 1 or args.fresh < 0:
        parser.error("reps and warmups must be positive; fresh must be nonnegative")
    report = {"environment": environment(), "parameters": {"reps": args.reps,
              "warmups": args.warmups, "fresh": args.fresh, "seed": ORDER_SEED}, "cases": []}
    jobs = [(name, None) for name in SYNTHETIC]
    for i, asset in enumerate(args.asset, 1):
        jobs.append(("asset" if i == 1 else f"asset_{i}", asset.resolve(strict=True)))
    for name, source in jobs:
        with tempfile.TemporaryDirectory(prefix="mten-bench-") as td:
            data, files = stage(Path(td), name, source)
            gc.collect()
            time_fixture(data, files, args.reps, args.warmups, args.fresh)
            report["cases"].append(data)
    ensure(environment() == report["environment"], "source files changed; rerun with one build")
    md = render(report)
    print(md)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True,
                                                           ensure_ascii=False, allow_nan=False) + "\n",
                                               encoding="utf-8")
        (args.out / "RESULTS.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
