# Verifying MeshTensor 0.2

The Python package version is **0.2.0**. The wire profiles are **1.0** for
a single static mesh and **1.1** for a static scene. A passing writer/reader
round trip alone does not establish conformance: both sides could share
the same mistake. The tests therefore include independent byte layouts,
an alternate GLB decoder for small fixtures and numerical checks on world
geometry.

## Reproduce the checks

Run these commands at the repository root after installing the checkout.
Only NumPy is required for the core suite. With no PyTorch installation,
the optional tensor-backend tests are skipped.

```sh
python -W error -m unittest discover -s tests
python -m unittest tests.test_audit_wire tests.test_audit_scene -v
python -m meshtensor validate examples/triangle.mten
python -m meshtensor validate examples/street-1000.mten
python examples/instancing.py
python benchmarks/audit.py --public
```

The final command checks the recorded benchmark report against its inputs
and tables. It does not time the machine running it. To measure a new
system, follow the [benchmark protocol](../benchmarks/README.md).

### Check an installed build, not a checkout on the import path

A test launched beside `meshtensor/` can pass even if package resources
are missing from the wheel. This POSIX example installs the package into
a fresh virtual environment and runs outside the source tree. It uses a
new temporary directory and prints its location for later cleanup.

```sh
(
  set -eu
  here=$(pwd)
  tmp=$(mktemp -d)
  printf 'Test directory: %s\n' "$tmp"
  unset PYTHONPATH
  python3 -m venv "$tmp/env"
  . "$tmp/env/bin/activate"
  cp -R tests examples docs "$tmp/"
  cd "$tmp"
  python -m pip install "$here"
  python -c 'from pathlib import Path; import meshtensor, sys; assert Path(meshtensor.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())'
  mten --version
  mten demo one.mten
  mten demo street.mten --scene --count 12
  mten validate one.mten
  mten validate street.mten
  python -W error -m unittest discover -s tests
)
```

The installation step may fetch build requirements and NumPy. The tests
themselves need no network, asset downloads, GPU or 3D editor. To exercise
both tensor backends, install CPU PyTorch in the test environment before
running the full suite.

## What can go wrong

| Failure mode | Check and expected result |
|:--|:--|
| A stale recipe survives a profile or pose change. | [Scene interchange](../tests/test_audit_scene.py) imports the static Relay GLB unchanged, as a scene and with a translated root. Only the unchanged static result keeps the original authoring data. Other imports explicitly report incompatible fields instead of attaching a recipe that the next validation would reject. |
| A face points into a different prototype even though the global index is in range. | [Wire audits](../tests/test_audit_wire.py) use hand-built data with freshly computed CRCs. The face must stay within its own vertex span. Mesh IDs, contiguous spans, profile versions and transform validity are checked separately from checksums. |
| Training sees one local model in place of all world-space instances. | [ML scene tests](../tests/test_ml_scene.py) require an explicit choice of layout. A single-mesh loader rejects a scene. Shared data has per-prototype pointers; expanded data has per-instance pointers and rebased indices. |
| A small file expands to excessive numeric output. | The reader checks selected decoded columns before materializing them. The scene loader budgets the resulting arrays, including requested features, pointers and index widths. Tests accept exact budgets and reject budgets one byte below the requirement. |
| A reflection makes the visible faces point inward. | [Affine checks](../tests/test_audit_scene.py) compare normals with an independent inverse-transpose calculation and with transformed triangle edges. The suite checks winding, tangent handedness, nonuniform scales and basis changes across 512 affine placements. |
| Formatting a scene as JSON moves unrelated objects. | A separate test reconstructs 193 placement matrices, including extreme Euler configurations and a shear, checks the float32 bits, then edits one row while comparing all other transforms. |
| An edit silently discards custom columns or rewrites every instance. | [Authoring tests](../tests/test_scene_recipe.py) check shared and local edits, mesh replacement, index rebasing and rejection of edits when dependent data cannot safely be retained. |
| A failed command leaves a broken file. | [CLI tests](../tests/test_cli.py) exercise error exits and output protection. [Scene CLI cases](../tests/test_scene_recipe.py) include projection, sampling and expansion limits. |

For exact bytes, checksums and independent compressed streams, see
[reader conformance](VALIDATION.md). For the GLB subset and information
that may not survive conversion, see [GLB interchange](GLB.md).

## Interpreting the street example

The [1,000-instance asset](../examples/street-1000.mten) stores a single
prototype with **424 vertices and 320 triangles**. Expanding it gives
424,000 vertices and 320,000 triangles. In [instancing.py](../examples/instancing.py),
the numeric arrays without colors total 60,960 bytes for the shared layout
and 12,836,016 bytes for the world layout. These are sums of array payloads,
not file sizes or peak process memory. A change to 24 lid vertices affects
all 1,000 placements without rewriting their transforms.

For comparable timing, look at **file to world batch**, not the difference
between loading one shared mesh and loading every copy. A generated street
with repeated objects is not representative of a unique sculpture. A file
with an editable recipe need not have the same size as a GLB conversion
of the same geometry.

## Limits of the evidence

- Directory inspection and selected-field reads do not validate all payloads.
  For complete checks, call `validate`. CRC detects accidental corruption;
  it does not authenticate a file.
- Input and output byte budgets are separate. They do not cap temporary
  allocations, the interpreter or process RSS. Do not truncate or modify
  a file in place while live memory maps refer to it.
- The tests cover static geometry. They do not establish identical rendering
  in every viewer, training quality, GPU speed or equivalence of all GLB
  features. Preview pixels can depend on installed fonts and libraries.
- A passing suite covers the stated cases, not all input combinations,
  operating systems or Python and dependency versions.
