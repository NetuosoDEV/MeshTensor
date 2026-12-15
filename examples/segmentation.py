"""From a named-part MeshTensor mesh to a point segmentation training example.

Run from the project root:
    python examples/segmentation.py examples/relay.mten points.npz
No Torch, renderer, or image data needed. Refuses to overwrite outputs.
"""
from pathlib import Path
import argparse
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshtensor import codec, ml


def example(path, count=4096, seed=19):
    arrays, metadata = codec.read(path, fields=["positions", "indices", "colors"])
    points, face_ids, weights = ml.sample_surface(arrays, count, seed=seed, return_info=True)
    targets, names = ml.part_targets(metadata, face_ids, triangle_count=len(arrays["indices"]))
    # Only continuous attributes use barycentric interpolation, never class IDs.
    triangles = arrays["indices"][face_ids]
    colors = np.einsum("ij,ijk->ik", weights, arrays["colors"][triangles]).astype("f4")
    # Preserve material/appearance attributes separately from local class IDs.
    return {"points": points, "colors": colors, "part_ids": targets,
            "part_names": np.asarray(names, dtype=np.str_), "face_ids": face_ids,
            "barycentric": weights}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    data = example(args.source)
    with args.destination.open("xb") as out:
        np.savez_compressed(out, **data)
    for key, array in data.items():
        print(key, array.shape, array.dtype)
    counts = np.bincount(data["part_ids"], minlength=len(data["part_names"]))
    print("Points per local part:", dict(zip(data["part_names"].tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
