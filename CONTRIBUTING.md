# Working on MeshTensor

Start in the repository root with Python 3.10 or later. Use a virtual
environment and install the checkout, not an unrelated package with a
similar name.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -W error -m unittest discover -s tests
python examples/instancing.py
```

NumPy is required. The CPU tensor adapter tests run only when PyTorch
is installed. The optional preview scripts need Pillow 10.1 or newer.
Neither a GPU nor an online service is needed for the tests.

## Reporting a problem

Use a minimal, redistributable scene. Prefer a short JSON recipe or a
small generator over a model dump. Include the command or Python call,
expected and actual output, and versions of MeshTensor, Python and NumPy.
Remove filenames, node names and extras that should not be public.
`mten info --full` includes arbitrary metadata, not just dimensions.

## Changing the format or SDK

- Keep one change per pull request. Add a failing example or a regression
  test, then run the relevant suite. When touching the CLI, check the
  installed `mten` command from outside the checkout as well.
- For wire changes, update the [specification](docs/SPEC.md) and include
  an independent fixture. A writer and reader sharing the same defect
  can still round-trip. Preserve the 1.0 fixtures.
- For instancing, test a shared asset, two distinct assets with identical
  geometry, a reflected transform and an explicit expansion budget.
- For GLB conversion, list anything lost or approximated. Do not claim
  byte-for-byte file preservation from matching decoded geometry.
- For performance claims, compare equivalent outputs using the
  [benchmark protocol](benchmarks/README.md). Report sizes separately from
  time, memory, rendering speed and model performance. Timings are not
  pass/fail test thresholds.

## Rebuilding the illustrations

```sh
python -m pip install 'Pillow>=10.1'
python examples/preview.py relay.png
python examples/street_preview.py street.png
```

The scripts create new files in the current directory and refuse to
overwrite them. They rasterize the included meshes on the CPU. Font
availability and library versions can change the pixels. Review the
result before replacing a checked-in illustration.
