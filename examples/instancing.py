"""Compare two NumPy layouts and a shared edit on the included 1,000-bin scene.

    python examples/instancing.py
"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
from meshtensor import codec, ml, scene


def numeric_bytes(batch):
    return sum(x.nbytes for x in batch.values() if isinstance(x, np.ndarray))


def run(path):
    unique = ml.load_scene(path)  # 424 local vertices shared by 1,000 placements
    world = ml.load_scene(path, flatten=True)  # 424,000 world-space vertices
    refs = unique["instance_mesh_ids"]
    assert unique["mesh_ids"] == ("trash_bin",)
    assert len(refs) == 1000 and not np.any(refs)
    assert len(world["positions"]) == len(unique["positions"]) * len(refs)
    for i in (0, 341, 999):
        block = world["positions"][world["vertex_ptr"][i]:world["vertex_ptr"][i+1]]
        m = unique["instance_transforms"][i]
        expected = unique["positions"].astype(np.float64) @ m[:,:3].T + m[:,3]
        np.testing.assert_allclose(block, expected, rtol=1e-6, atol=1e-6)

    arrays, md = codec.read(path, scene=True)
    changed, changed_md = scene.edit_asset(arrays, md, "trash_bin", "lid", {"color":"#FF564D"})
    assert np.array_equal(arrays["instance_transforms"], changed["instance_transforms"])
    assert np.count_nonzero((changed["colors"] != arrays["colors"]).any(axis=1)) == 24
    edited = ml.flatten_scene(changed, changed_md, attributes=("colors",))
    v = len(unique["positions"])
    # Find the affected local rows rather than assuming a label is a fixed index.
    affected = np.any(changed["colors"] != arrays["colors"], axis=1)
    copies = edited["colors"].reshape(len(refs), v, 4)
    assert np.all(copies[:,affected] == changed["colors"][affected])
    print("File bytes:", path.stat().st_size)
    print("Unique geometry:", unique["positions"].shape, unique["indices"].shape)
    print("Placements:", unique["instance_transforms"].shape)
    print("Expanded geometry:", world["positions"].shape, world["indices"].shape)
    print("Numeric batch bytes, no colors:", numeric_bytes(unique), "vs", numeric_bytes(world))
    print("One prototype edit →", len(refs), "matching lids; unchanged placements.")


if __name__ == "__main__":
    run(HERE/"street-1000.mten")
