"""Render the included Relay asset and its surface labels with NumPy + Pillow.

    python examples/preview.py relay.png

This demonstration is a small orthographic rasterizer, not a general GLB
renderer. It only reads the positions, indices, normals, colors and parts.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))

from meshtensor import codec, ml

W, H, SS = 1440, 850, 2
CENTER = np.array([0., .97, .05])
SCALE = 263.
NSAMPLE = 24576
PALETTE = [
    "00b6ef", "6c9cff", "3cc8ad", "3f8ffc", "ffe750", "ff8146",
    "fd6256", "fff8c1", "dcdafa", "ffb9ae", "8eddff", "896bfd",
    "fff75d", "ffaf50", "ff7497", "f49d5f", "bde1d6", "ffd644",
]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def project(p):
    view = unit(np.array([.44, .265, 1.]))
    right = unit(np.cross([0, 1, 0], view))
    up = unit(np.cross(view, right))
    projected = (p - CENTER) @ np.stack([right, -up, view]).T
    projected[:, :2] = (projected[:, :2] * SCALE + [306., 315.]) * SS
    return projected, view


def raster(mesh, *, projection=project, shape=(622,622), key_direction=(-.6,.75,.86)):
    """Barycentric interpolation and orthographic depth buffering."""
    xyd, view = projection(mesh["positions"])
    width, height = shape[0] * SS, shape[1] * SS
    depth = np.full((height, width), -np.inf, np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    key = unit(np.array(key_direction))
    fill = unit(np.array([1., .1, -.5]))
    for face in mesh["indices"]:
        v = xyd[face]
        x0, y0 = np.maximum(np.floor(v[:, :2].min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(v[:, :2].max(axis=0)).astype(int), [width - 1, height - 1])
        a, b, c = v[:, :2]
        u, t = b - a, c - a
        det = u[0] * t[1] - u[1] * t[0]
        if det >= -1e-8:
            continue
        dy, dx = np.ogrid[y0:y1+1, x0:x1+1]
        x, y = dx - a[0], dy - a[1]
        f = (x*t[1] - y*t[0]) / det
        g = (u[0]*y - u[1]*x) / det
        area = np.s_[y0:y1+1, x0:x1+1]
        z = (1-f-g)*v[0, 2] + f*v[1, 2] + g*v[2, 2]
        ok = (f >= -1e-7) & (g >= -1e-7) & (f+g <= 1.0000001) & (z > depth[area])
        if not np.any(ok):
            continue
        depth[area][ok] = z[ok]
        weights = np.column_stack((1-f[ok]-g[ok], f[ok], g[ok]))
        normals = unit(weights @ mesh["normals"][face])
        color = weights @ mesh["colors"][face, :3]
        light = .30 + .92*np.maximum(normals@key, 0) + .13*np.maximum(normals@fill, 0)
        rim = np.clip(1 - normals@view, 0, 1)**4 * .15
        spec = np.maximum(normals@unit(view+key), 0)**50 * .27
        rgb[area][ok] = color * light[:, None] + rim[:, None]*[.28, .64, 1.] + spec[:, None]
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.rint(255 * np.clip(rgb, 0, 1)**(1/2.2)).astype(np.uint8)
    rgba[:, :, 3] = np.isfinite(depth).astype(np.uint8)*255
    return Image.fromarray(rgba), depth


def cloud(mesh, metadata, depth):
    p, faces, _ = ml.sample_surface(mesh, NSAMPLE, seed=15, return_info=True)
    ids, names = ml.part_targets(metadata, faces, triangle_count=len(mesh["indices"]))
    xyd, _ = project(p)
    colors = np.array([tuple(bytes.fromhex(s)) for s in PALETTE], dtype=float)
    out = Image.new("RGBA", depth.shape[::-1])
    draw = ImageDraw.Draw(out)
    for i in np.argsort(xyd[:, 2]):
        x, y, z = xyd[i]
        gap = depth[round(y), round(x)] - z
        if gap > .025:
            continue  # Samples on occluded faces must not shine through the front.
        radius = 1.7 * SS
        color = colors[ids[i]] * np.clip(.92 + z*.4, .63, 1)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=tuple(color.astype(int)))
    return out, len(names)


def font(px, bold=False, mono=False):
    face = "DejaVuSansMono" if mono else "DejaVuSans"
    face += "-Bold.ttf" if bold else ".ttf"
    try:
        return ImageFont.truetype(face, size=px * SS)
    except OSError:
        return ImageFont.load_default(size=px * SS)


def render():
    mesh, metadata = codec.read(HERE/"relay.mten")
    solid, depth = raster(mesh)
    dots, parts = cloud(mesh, metadata, depth)
    y, x = np.ogrid[0:H*SS, 0:W*SS]
    x, y = x.astype(np.float32)/SS, y.astype(np.float32)/SS
    d = np.minimum((x-365)**2, (x-1075)**2)
    mist = np.exp(-d/93000 - (y-395)**2/125000)
    floor = np.exp(-d/28000 - (y-657)**2/480)
    base = np.array([10., 17., 29.], dtype=np.float32)
    bg = base + mist[...,None]*np.array([15., 24., 30.], dtype=np.float32)
    bg *= 1 - .66*floor[...,None]
    image = Image.fromarray(bg.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    white, dim, mint, rule = "#F2F7FF", "#A1B7CB", "#6CEBD2", "#31485E"

    def text(x, y, label, face, color=white, anchor="lm"):
        draw.text((x*SS,y*SS), label, font=face, fill=color, anchor=anchor)

    def line(x,y,u,v):
        draw.line((x*SS,y*SS,u*SS,v*SS), fill=rule, width=SS)

    text(58,61,"MeshTensor",font(42,bold=True))
    text(1382,64,"RELAY   /   MTEN 1.0",font(20,mono=True),mint,"rm")
    line(58,113,1382,113)
    line(720,149,720,686)
    image.paste(solid,(59*SS,103*SS),solid)
    image.paste(dots,(769*SS,103*SS),dots)
    line(58,718,1382,718)
    heading = font(26,bold=True)
    detail = font(20)
    text(58,762,"01   /   Triangle mesh",heading)
    text(58,805,f"{len(mesh['positions']):,} vertices   ·   {len(mesh['indices']):,} triangles",detail,dim)
    text(765,762,"02   /   Part labels",heading)
    text(765,805,f"{NSAMPLE:,} surface samples   ·   {parts} named parts",detail,dim)
    return image.resize((W,H), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    path = parser.parse_args().destination
    preview = render()
    with path.open("xb") as stream:
        preview.save(stream, format="PNG", optimize=True)
