# Benchmark protocol

[Results](RESULTS.md) · [Raw samples](results.json) · [Harness](scene_ab.py) · [Checks](../docs/REVIEW_BENCH.md)

The question is whether storing a mesh once helps when many objects refer to it, and what it costs to expand it for a model. The comparison uses **one SDK revision**. GLB itself supports sharing meshes; the GLB controls use that feature.

## Reproduce

Run from a source checkout with Python 3.10+ and NumPy 1.24+ (`python -m pip install -e .`). No GPU, PyTorch or network is needed for the built-in fixtures.

```sh
# Check the supplied report against this checkout, without rerunning timings.
python benchmarks/audit.py --public

# Offline smoke test: 12 street placements and a triangle.
python benchmarks/scene_ab.py --quick --out bench-out/smoke
python benchmarks/audit.py bench-out/smoke

# Full offline run: 1,000 placements, triangle and both grids.
python benchmarks/scene_ab.py --out bench-out/local
python benchmarks/audit.py bench-out/local
```

To reproduce the **five-case** report, also provide the published [Khronos sphere sample](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/MetalRoughSpheresNoTextures/README.md). The script checks the GLB digest before decoding. Only the following download needs a network connection:

```sh
mkdir -p benchmarks/inputs
curl -fL 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/MetalRoughSpheresNoTextures/glTF-Binary/MetalRoughSpheresNoTextures.glb' \
  -o benchmarks/inputs/spheres.glb
python benchmarks/scene_ab.py --spheres benchmarks/inputs/spheres.glb --out bench-out/full
python benchmarks/audit.py --public bench-out/full
```

Use `--asset model.glb` for additional supported static GLBs without an SDK authoring marker or GPU-instancing extension. Use `--count 100` to vary placements (2–1,000). For custom results omit `--public`. Each `--out` run replaces `RESULTS.md` and `results.json` in the target directory. Keep local results outside the repository's tracked files; even hashes, bounds and sizes can identify a model.

## Inputs

| Name | Purpose |
|:--|:--|
| `street` | Generated from [one bin](../meshtensor/trash_bin.json). The standard GLB has one mesh and 1,000 nodes with matrices. No SDK-specific authoring fields. The regular transforms compress particularly well. |
| `triangle` | One face. Includes GLB metadata in both MTEN conversions, so this is not the minimal wire-format example. |
| `terrain` | A generated 257 × 257 grid with positions, normals, UVs and 131,072 triangles. |
| `permuted` | Identical surface and winding with vertex and face order shuffled (PCG64, seed 137). Tests sensitivity to data locality. |
| `spheres` | Metal-Rough Spheres (textureless), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), Krill Gavrilov / Open CASCADE Technology. The same sphere geometry occurs 98 times with different materials, plus four label meshes. GLB SHA-256: `5e677f260ec0f366967a6e9545de2f3dab2a160e307b9bcb9d050cd2028f63f8`. |

The street **authoring control** is separate. It embeds the editable recipe in MTEN and GLB, checks both ordinary nodes and [EXT_mesh_gpu_instancing](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Vendor/EXT_mesh_gpu_instancing), and compares file sizes, not timings. The harness recolors one lid, saves and reloads the scene, then checks all affected and unaffected vertices. An exported, unrelated file does not update automatically.

## What is timed

The two GLB rows read the **same file** through this SDK's Python bridge. Flat storage bakes transforms into world-space vertices. Scene storage keeps unique local meshes, instance IDs, matrices and appearance bindings. Raw MTEN maps uncompressed arrays; zlib mode compresses columns selectively. A separate whole-file GLB + gzip-6 **size** control is not timed in the scene report.

| Column | Timed operation |
|:--|:--|
| Read all | File to native arrays, including appearance data. No texture-to-pixel decoding. |
| Read geometry | File to positions and indices, plus references, transforms and bindings for scenes. The GLB bridge may still read all binary data and additional attributes. |
| RAM → batch | Predecoded data to one world graph. Calls `pack_batch` or `flatten_scene`. Differences within a profile do not reflect compression costs. |
| File → batch | Independent end-to-end read and materialization. All rows produce float32 positions, int64 triangle indices, and two int64 boundary arrays for one graph. No appearance fields are required in this output. |

All four workloads include loader or batch validation where applicable and an extra CRC32 scan of output arrays. The first two columns do **not** represent equal amounts of work. The last column is the comparable end-to-end measure; do not sum columns. Byte counts for arrays are not peak process memory.

Files are staged and checked before timing. Three warm-ups precede 21 rounds per path. Each round shuffles the jobs using a seeded generator (3151). The runner sets common BLAS/OpenMP thread counts to one and records `perf_counter_ns` samples. No outliers are discarded. Median and p90 use the recorded samples, with linear interpolation for p90. Cache is warm; this is not disk throughput. Other CPUs, Python readers, vertex orderings and compression libraries may produce different numbers. These fixtures do not measure training quality, GPU performance, rendering, network time, cold reads, Draco or meshopt.

For an independent **flat-only** control, run `python benchmarks/run.py --quick` or `python benchmarks/run.py --out bench-out/flat`. This also times gzipped GLB and NumPy NPZ, separates metadata and unchecked mmap from verified reads, and optionally records first reads in fresh interpreters (Linux process RSS where available). Fresh interpreters still share the OS cache. This output uses a different schema from the scene report; `audit.py` checks scene reports only.
