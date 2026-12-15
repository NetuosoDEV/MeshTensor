# MeshTensor: file size and CPU timings

SDK 0.2.0, Python 3.12.16, NumPy 2.3.5, zlib 1.3.2, Linux x86_64, INTEL(R) XEON(R) PLATINUM 8573C. Warm-ups: 3. Measured rounds per path: 21. Median / p90 in milliseconds, warm filesystem cache. Sizes are in bytes.

**File → batch** compares the same output: one world-space graph. The two read columns return different representations: scene reads leave instances unexpanded. Each column is timed independently and includes a CRC32 pass over output arrays. Do not add the columns. Gzip is a size control only.

## street · auto: scene

Unique meshes: 1. Placements: 1,000. Unique vertices / triangles: 424 / 320. World vertices / triangles: 424,000 / 320,000.

| Path | Bytes | Read all | Read geometry | RAM → batch | File → batch |
|:--|--:|--:|--:|--:|--:|
| GLB → flat | 128,472 | 178.862 / 188.870 | 179.496 / 195.535 | 4.593 / 5.073 | 179.630 / 191.781 |
| GLB → scene | 128,472 | 42.711 / 50.041 | 43.762 / 51.943 | 9.019 / 10.342 | 54.135 / 59.985 |
| MTEN flat raw | 20,894,144 | 17.803 / 20.234 | 10.351 / 12.181 | 4.402 / 4.928 | 13.234 / 14.771 |
| MTEN flat zlib | 628,021 | 54.037 / 64.201 | 24.959 / 31.016 | 4.381 / 5.048 | 27.814 / 28.963 |
| MTEN scene raw | 78,368 | 0.676 / 0.886 | 0.827 / 1.112 | 8.833 / 10.162 | 9.613 / 10.963 |
| MTEN scene zlib | 5,141 | 0.817 / 1.066 | 0.992 / 1.301 | 9.106 / 10.206 | 9.585 / 10.337 |

**MTEN auto, zlib** vs plain GLB: -96.0%. GLB + gzip-6: **9,053 bytes** (MTEN vs gzip: -43.2%).

Scene arrays before compression: mesh references 4,000 B, matrices 48,000 B, bindings 4,000 B. World batch: 12,768,032 B. Max absolute position error against flat GLB: 0.

Separate control **with the editable recipe**: MTEN 75,680 B raw, 6,485 B zlib. GLB with the same recipe: 130,224 B using nodes (9,692 B gzipped), 50,012 B with EXT_mesh_gpu_instancing (6,232 B gzipped).

One lid recolor, saved and reloaded: 24 prototype vertices, 24,000 world vertices across 1,000 instances. Geometry and transforms were unchanged.

## triangle · auto: flat

Unique meshes: 1. Placements: 1. Unique vertices / triangles: 3 / 1. World vertices / triangles: 3 / 1.

| Path | Bytes | Read all | Read geometry | RAM → batch | File → batch |
|:--|--:|--:|--:|--:|--:|
| GLB → flat | 604 | 0.344 / 0.403 | 0.320 / 0.408 | 0.042 / 0.100 | 0.363 / 0.447 |
| GLB → scene | 604 | 0.466 / 0.646 | 0.507 / 0.583 | 0.309 / 0.426 | 0.790 / 0.860 |
| MTEN flat raw | 676 | 0.213 / 0.317 | 0.216 / 0.266 | 0.048 / 0.084 | 0.262 / 0.369 |
| MTEN flat zlib | 676 | 0.218 / 0.254 | 0.216 / 0.326 | 0.047 / 0.056 | 0.258 / 0.360 |
| MTEN scene raw | 1,380 | 0.355 / 0.511 | 0.570 / 0.699 | 0.312 / 0.372 | 0.693 / 0.839 |
| MTEN scene zlib | 1,380 | 0.370 / 0.526 | 0.523 / 0.653 | 0.325 / 0.413 | 0.657 / 0.762 |

**MTEN auto, zlib** vs plain GLB: +11.9%. GLB + gzip-6: **339 bytes** (MTEN vs gzip: +99.4%).

Scene arrays before compression: mesh references 4 B, matrices 48 B, bindings 4 B. World batch: 92 B. Max absolute position error against flat GLB: 0.

## terrain · auto: flat

Unique meshes: 1. Placements: 1. Unique vertices / triangles: 66,049 / 131,072. World vertices / triangles: 66,049 / 131,072.

| Path | Bytes | Read all | Read geometry | RAM → batch | File → batch |
|:--|--:|--:|--:|--:|--:|
| GLB → flat | 3,687,352 | 3.129 / 3.500 | 2.967 / 3.166 | 1.258 / 1.445 | 3.748 / 4.303 |
| GLB → scene | 3,687,352 | 3.711 / 4.120 | 3.447 / 3.760 | 2.344 / 2.654 | 5.371 / 5.594 |
| MTEN flat raw | 3,687,432 | 2.498 / 2.738 | 1.805 / 2.024 | 1.325 / 1.471 | 2.624 / 2.796 |
| MTEN flat zlib | 490,218 | 9.901 / 10.767 | 6.321 / 6.620 | 1.251 / 1.413 | 7.087 / 8.534 |
| MTEN scene raw | 3,688,136 | 2.782 / 3.153 | 2.307 / 2.536 | 2.436 / 2.990 | 3.782 / 4.061 |
| MTEN scene zlib | 490,922 | 10.070 / 10.786 | 6.824 / 7.274 | 2.430 / 2.591 | 8.444 / 10.541 |

**MTEN auto, zlib** vs plain GLB: -86.7%. GLB + gzip-6: **1,258,167 bytes** (MTEN vs gzip: -61.0%).

Scene arrays before compression: mesh references 4 B, matrices 48 B, bindings 4 B. World batch: 3,938,348 B. Max absolute position error against flat GLB: 0.

## permuted · auto: flat

Unique meshes: 1. Placements: 1. Unique vertices / triangles: 66,049 / 131,072. World vertices / triangles: 66,049 / 131,072.

| Path | Bytes | Read all | Read geometry | RAM → batch | File → batch |
|:--|--:|--:|--:|--:|--:|
| GLB → flat | 3,687,352 | 3.307 / 3.748 | 2.970 / 3.846 | 1.339 / 2.320 | 3.779 / 4.877 |
| GLB → scene | 3,687,352 | 3.705 / 5.262 | 3.507 / 3.939 | 2.367 / 3.485 | 5.639 / 6.618 |
| MTEN flat raw | 3,687,432 | 2.557 / 3.010 | 1.791 / 2.104 | 1.305 / 2.215 | 2.679 / 2.824 |
| MTEN flat zlib | 1,991,589 | 12.182 / 14.067 | 7.333 / 14.360 | 1.295 / 1.911 | 7.555 / 8.438 |
| MTEN scene raw | 3,688,136 | 2.813 / 4.198 | 2.261 / 3.506 | 2.448 / 3.694 | 4.289 / 5.325 |
| MTEN scene zlib | 1,992,293 | 12.092 / 13.512 | 7.147 / 8.360 | 2.427 / 2.810 | 8.930 / 12.282 |

**MTEN auto, zlib** vs plain GLB: -46.0%. GLB + gzip-6: **2,440,611 bytes** (MTEN vs gzip: -18.4%).

Scene arrays before compression: mesh references 4 B, matrices 48 B, bindings 4 B. World batch: 3,938,348 B. Max absolute position error against flat GLB: 0.

## spheres · auto: scene

Unique meshes: 5. Placements: 102. Unique vertices / triangles: 7,013 / 12,209. World vertices / triangles: 528,291 / 1,040,409.

| Path | Bytes | Read all | Read geometry | RAM → batch | File → batch |
|:--|--:|--:|--:|--:|--:|
| GLB → flat | 291,316 | 58.399 / 72.317 | 54.685 / 57.817 | 11.792 / 15.576 | 65.300 / 71.761 |
| GLB → scene | 291,316 | 10.962 / 11.804 | 10.412 / 16.537 | 16.948 / 17.743 | 27.471 / 38.927 |
| MTEN flat raw | 25,201,764 | 16.951 / 18.258 | 13.491 / 16.705 | 10.714 / 11.751 | 19.530 / 22.382 |
| MTEN flat zlib | 2,111,427 | 62.834 / 65.332 | 51.679 / 55.608 | 10.816 / 11.661 | 61.084 / 65.630 |
| MTEN scene raw | 356,604 | 2.130 / 2.967 | 3.498 / 3.813 | 17.134 / 17.687 | 19.175 / 22.063 |
| MTEN scene zlib | 137,791 | 3.049 / 4.278 | 4.186 / 4.364 | 16.846 / 20.297 | 19.273 / 21.347 |

**MTEN auto, zlib** vs plain GLB: -52.7%. GLB + gzip-6: **118,986 bytes** (MTEN vs gzip: +15.8%).

Scene arrays before compression: mesh references 408 B, matrices 4,896 B, bindings 408 B. World batch: 31,309,340 B. Max absolute position error against flat GLB: 4.65661e-10.

Source omissions in flat: non-mesh nodes (transforms baked).

[Raw samples](results.json) · See benchmarks/README.md for the protocol.
