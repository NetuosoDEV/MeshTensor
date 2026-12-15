"""Small, deterministic depth sketches for a text-only consumer."""
from __future__ import annotations

import numpy as np

from .ml import sample_surface


def sketch(mesh, *, resolution=20) -> dict:
    """Three approximate orthographic depth maps in a shared scale.

    No metadata text is copied, no orientation or class is inferred. Rows run
    top-to-bottom. Sampled surfaces only: these are not conservative occupancy
    tests, geometry encodings or collision meshes.
    """
    if type(resolution) is not int or not 8 <= resolution <= 24:
        raise ValueError("resolution must be an integer from 8 to 24")
    points = sample_surface(mesh, 65536, seed=0).astype(np.float64)
    p = mesh["positions"]
    lo, hi = p.min(axis=0).astype(np.float64), p.max(axis=0).astype(np.float64)
    extent = hi - lo
    centered = (points - (hi + lo) * .5) / extent.max()
    shades = ".:-=+*#%@"
    views = {}
    # Axes are signed, one-based, to express mirrored right/up directions.
    for depth, right, up in ((2, 1, 2), (0, -3, 2), (1, 1, -3)):
        def pixel(axis):
            f = centered[:, abs(axis) - 1] * np.sign(axis) + 0.5
            return np.clip((f * resolution).astype(np.int64), 0, resolution - 1)
        x, y = pixel(right), pixel(-up)
        if extent[depth] > 0:
            z = (points[:, depth] - lo[depth]) / extent[depth]
            z = np.rint(np.clip(z, 0, 1) * (len(shades) - 1)).astype(np.int8)
        else:
            z = np.full(len(points), len(shades) // 2, dtype=np.int8)
        image = np.full((resolution, resolution), -1, dtype=np.int8)
        np.maximum.at(image, (y, x), z)
        def axis_name(index):
            return ("+" if index > 0 else "-") + "XYZ"[abs(index)-1]
        views[axis_name(depth+1)] = {
            "right": axis_name(right), "up": axis_name(up),
            "rows": ["".join((" " + shades)[v + 1] for v in row.tolist()) for row in image],
        }
    return {
        "samples": len(points), "resolution": resolution,
        "bounds": [lo.tolist(), hi.tolist()],
        "legend": "View from given axis; space=no sample; far to near " + shades,
        "views": views,
    }
