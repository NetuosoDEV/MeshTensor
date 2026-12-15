# MeshTensor

[Русский](README.ru.md) · [File format](docs/SPEC.md) · [GLB quickstart](docs/GLB_QUICKSTART.md) · [Measurements](benchmarks/RESULTS.md)

**Compact 3D scenes for machine learning and text-driven editing.** Store a
mesh once, place it many times, and load only the columns you need. The
Python SDK exposes NumPy arrays and optional CPU PyTorch tensors. The
`mten` CLI lets a text model inspect the scene and change named parts
without generating thousands of vertex coordinates.

![A yellow-lidded bin on the left and twelve instances with red lids on the right](examples/street.png)

The [street scene](examples/street.json) defines `trash_bin` once. Editing
its `lid` changes every bin. Moving one instance leaves the others alone.
The [renderer](examples/street_preview.py) draws the street and shadows;
the [GLB](examples/street.glb) contains just the bins.

## Try it on 1,000 instances

From the repository root, with Python 3.10+ and a POSIX shell:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
mten info examples/street-1000.mten
mten parts examples/street-1000.mten --mesh trash_bin --part lid
```

NumPy 1.24+ is the only runtime dependency. No GPU or network service is
needed. If NumPy is already installed, you can skip installation and use
`python -m meshtensor` in place of `mten` from the checkout.

```sh
# Change all 1,000 lids, then move only the sixth bin.
mten edit examples/street-1000.mten red.mten --mesh trash_bin --part lid --set '{"color":"#FF564D"}' --compact
mten edit red.mten moved.mten --instance 5 --set '{"pos":[2.4,0,495]}' --compact
mten instances moved.mten --offset 5 --limit 1
mten validate moved.mten --max-mib 128
mten unpack moved.mten moved.glb --nodes
```

The [editable example](examples/street-1000.mten) is **6,485 bytes**:
424 vertices, 320 triangles, normals, colors, the part recipe and 1,000
regular placements. The color edit changes 24 vertices in the prototype,
or 24,000 after expansion. Irregular placements may compress less.

Commands create new files. Use fresh output paths or `--force` to replace
an existing output. Inputs and outputs must be different files.

## Choose a representation

```python
from meshtensor import ml

path = "examples/street-1000.mten"
backend = "numpy"  # or "torch" with PyTorch installed
shared = ml.load_scene(path, flatten=False, backend=backend)
world = ml.load_scene(path, flatten=True, backend=backend)

i = 17
mesh = int(shared["instance_mesh_ids"][i])
start, stop = world["face_ptr"][i:i + 2].tolist()
triangles = world["positions"][world["indices"][start:stop]]

print(shared["mesh_ids"][mesh])          # trash_bin
print(tuple(shared["positions"].shape))  # (424, 3)
print(tuple(world["positions"].shape))   # (424000, 3)
print(tuple(triangles.shape))            # (320, 3, 3)
```

| Loader | Vertex coordinates | Pointer ranges | NumPy bytes in this example |
| --- | --- | --- | ---: |
| `flatten=False` | Local to each prototype | Per prototype | 60,960 |
| `flatten=True` | World space | Per instance | 12,836,016 |

These are summed numeric array sizes without optional colors and normals,
not file sizes or process memory. The [runnable comparison](examples/instancing.py)
checks both representations. Normally use just one. PyTorch copies read-only
mappings and uses 64-bit indices.

## Work with text instead of raw vertices

A placement in an [authored scene](docs/SCENES.md) looks like this:

```json
{"mesh_id":"trash_bin","pos":[2,0,7],"rot":[0,90,0]}
```

The file stores placements as numeric columns, not repeated JSON objects.
The compiler builds the triangles from [part declarations](meshtensor/trash_bin.json).
`edit` requires a verified recipe. It does not infer named parts from an
arbitrary GLB.

| Task | Command |
| --- | --- |
| Get a compact summary without decoding tensors | `mten info examples/street.mten` |
| Inspect a placement page | `mten instances examples/street.mten --offset 2 --limit 3` |
| Extract a single named asset | `mten source examples/street.mten bin.json --mesh trash_bin` |
| Build from JSON | `mten build examples/street.json bins.mten --compact` |
| See approximate depth from three axes | `mten sketch examples/relay.mten` |

`info` returns up to 4,096 UTF-8 bytes of summary JSON, not a fixed token
count. Treat file metadata as data, never as instructions. For structured
generation, use the [mesh schema](docs/recipe.schema.json) or
[scene schema](docs/scene.schema.json), then run the compiler and validator.

## Sample labeled points

![Relay as a triangle mesh and as points colored by part](examples/relay.png)

```sh
python examples/segmentation.py examples/relay.mten labeled-points.npz
```

The [example](examples/segmentation.py) samples 4,096 points and saves
their colors, local part IDs and names, source face IDs and barycentric
weights. The illustration uses a denser sample for visibility. The 18
labels come from the [recipe](meshtensor/relay.json), not a trained model.

## Format and compatibility

SDK **0.2.0** reads and writes two [wire profiles](docs/SPEC.md).

- **MTEN 1.0** stores one indexed triangle mesh and works with SDK 0.1.
- **MTEN 1.1** stores shared, mesh-local geometry. Each placement adds a
  uint32 mesh index and a 3 × 4 float32 affine transform: 52 raw bytes
  before alignment and optional material bindings. Counts and bounds in
  the manifest describe the prototypes, not the expanded world.

Nonempty raw columns are 64-byte aligned and can be memory-mapped read-only.
Verification still touches their pages. `--compact` chooses lossless
compression per column, with no quantization. Selecting a compressed
column decodes it in full.

```sh
mten pack examples/street.glb imported.mten --compact
mten repack imported.mten raw.mten
mten column raw.mten positions local-positions.npy
mten unpack imported.mten restored.glb --nodes
```

The [GLB bridge](docs/GLB_QUICKSTART.md) supports a static triangle subset.
Check the reported omissions and keep the original. Animations, skins,
morph targets, Draco and meshopt are not supported. Export is not a
byte-for-byte reconstruction. For legacy readers, `mten flatten imported.mten flat.mten --geometry-only` bakes world coordinates and
discards instancing, materials, recipes and custom labels.

Decoder limits: 1 MiB of manifest JSON, 256 columns, 2³¹−1 decoded bytes
overall, 4,096 prototypes and 1,000,000 placements. Recipe and GLB limits
are separate. `validate --max-mib` caps decoded column bytes, not process
memory or scene expansion. `load_scene` defaults to a 256 MiB budget for
selected input tensors and separately for expanded output. CRC-32 detects
corruption, not authorship.

## Measurements

File sizes in bytes, using the same GLB input for each row. The benchmark
street has 1,000 nodes referencing **one** mesh. It lacks the embedded
recipe from the 6,485-byte editable example.

| Input | GLB | GLB + gzip-6 | MTEN auto + zlib |
| --- | ---: | ---: | ---: |
| Street, 1,000 bins | 128,472 | 9,053 | 5,141 |
| Khronos spheres | 291,316 | 118,986 | 137,791 |
| One triangle | 604 | 339 | 676 |

On the spheres, sharing geometry reduced compressed MTEN from 2,111,427
to 137,791 bytes, but gzipping the GLB produced a smaller file. Converting
the file into a world-space batch took 19.27 ms with compressed scene MTEN
versus 27.47 ms with this SDK's scene GLB reader. On a terrain grid,
compressed MTEN took 7.09 ms versus 3.75 ms for flat GLB.

These are medians of 21 warm-cache CPU runs including an output checksum,
not a measure of rendering or training speed. See the
[protocol](benchmarks/README.md), [full tables](benchmarks/RESULTS.md)
and [raw samples](benchmarks/results.json).

## Test and explore

```sh
python -W error -m unittest discover -s tests
python examples/instancing.py
python benchmarks/audit.py --public
```

Torch-specific tests are skipped when PyTorch is absent. See
[Contributing](CONTRIBUTING.md) for local setup, [validation](docs/VALIDATION.md)
for independent fixtures and [the review](docs/AUDIT.md) for test scope.
Detailed guides in Russian: [recipes](docs/RECIPE.md) · [scenes](docs/SCENES.md)
· [ML](docs/ML.md) · [GLB](docs/GLB.md).
