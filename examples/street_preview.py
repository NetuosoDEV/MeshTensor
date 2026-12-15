"""Render shared prototype and all its placements after just one part edit.

Run: python examples/street_preview.py street.png
NumPy + Pillow; no GPU, Blender or network. The ground is a presentation aid
drawn by this example, not another copy of the mesh in the .mten scene.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from meshtensor import codec, ml, scene
from preview import SS, font, raster, unit

BG = (10, 17, 29)
W, H = 1600, 900
MINT, AMBER, CORAL = "#69EBD0", "#FFBD49", "#FF726C"
WHITE, GRAY = "#F3F9FF", "#ADBDCD"
KEY = [.65, 1., .8]


def projection(positions, direction, size, border):
    view = unit(np.array(direction))
    right = unit(np.cross([0, 1, 0], view))
    up = unit(np.cross(view, right))
    basis = np.stack([right, -up, view]).T
    viewxy = positions @ basis[:, :2]
    shift = (viewxy.min(0)+viewxy.max(0))*.5
    pixel = min((np.array(size)-2*border)/np.ptp(viewxy,axis=0))
    center = np.array(size)*.5

    def project(points):
        p = points @ basis
        p[:,:2] = ((p[:,:2]-shift)*pixel+center)*SS
        return p, view

    def plane():
        j, i = np.ogrid[:size[1]*SS,:size[0]*SS]
        u = (i.astype("f4")/SS-center[0])/pixel+shift[0]
        v = (j.astype("f4")/SS-center[1])/pixel+shift[1]
        # Ray-plane intersection, Y=0, in the same orthographic frame.
        x = u*right[0]+v*(-up[0]+up[1]*view[0]/view[1])
        z = u*right[2]+v*(-up[2]+up[1]*view[2]/view[1])
        return x.astype("f4"), z.astype("f4")
    return project, plane


def street_floor(size, plane):
    x, z = plane()
    ax, az = abs(x), abs(z)
    road = np.zeros((*x.shape,3), dtype="f4")
    road[:] = (31,44,59)
    road[ax>1.20] = (66,83,94)
    road[(ax>1.20) & (ax<1.31)] = (120,143,148)
    road[(ax>1.30) & ((z%1)<.018)] = (42,57,72)
    road[(ax>1.08) & (ax<1.10)] = (112,133,148)
    road[(ax<.031) & ((z%1.4)<.72)] = (244,208,133)
    road[(ax>2.16)] = (19,40,49)
    road[(ax>2.15)&(ax<2.19)] = (55,101,104)
    fade = np.minimum(np.clip((2.68-ax)/.58,0,1), np.clip((7.3-az)/1.3,0,1))
    return Image.fromarray((BG + (road-BG)*fade[:,:,None]).astype("u1"))


def panel(mesh, size, *, street):
    direction = [.97,.95,.42] if street else [.74,.55,1.]
    p = mesh["positions"]
    project, floor = projection(p,direction,size,24 if street else 45)
    geometry, _ = raster(mesh,projection=project,shape=size,key_direction=KEY if street else [-.58,1.,.88])
    if street:
        image = street_floor(size,floor)
    else:
        j,i = np.ogrid[:size[1]*SS,:size[0]*SS]
        r = ((i/SS - size[0]*.5)/230)**2+((j/SS - size[1]*.5)/235)**2
        image = Image.fromarray((np.array(BG)+np.exp(-r[...,None])*[14,25,29]).astype("u1"))
    ground = p - p[:,1:2] * (np.array(KEY) if street else [-.27,1.,.12])
    screen = project(ground)[0]
    mask = Image.new("L",image.size)
    draw = ImageDraw.Draw(mask)
    for tri in mesh["indices"]:
        draw.polygon([tuple(x) for x in screen[tri,:2]],fill=140)
    image.paste((0,5,15),(0,0,*image.size),mask.filter(ImageFilter.GaussianBlur((3 if street else 11)*SS)))
    image.paste(geometry,mask=geometry)
    return image


def render():
    raw, meta = codec.read(HERE/"street.mten",scene=True)
    new, md = scene.edit_asset(raw,meta,"trash_bin","lid",{"color":"#FF564D"})
    flat = ml.flatten_scene(new, md, attributes=("colors","normals"))
    assert len(raw["positions"])==424 and len(flat["positions"]) == 12*424
    assert len(meta["scene"]["meshes"]) == 1
    assert np.array_equal(new["instance_transforms"],raw["instance_transforms"])
    assert np.count_nonzero((new["colors"] != raw["colors"]).any(axis=1)) == 24
    image=Image.new("RGB",(W*SS,H*SS),BG)
    image.paste(panel(raw,(450,550),street=False),(28*SS,152*SS))
    image.paste(panel(flat,(1038,550),street=True),(519*SS,152*SS))
    draw=ImageDraw.Draw(image)

    def line(x,y,u,v):
        draw.line((x*SS,y*SS,u*SS,v*SS),fill="#304257",width=SS)

    def text(x,y,label,px,color=WHITE,*,bold=False,mono=False,right=False):
        draw.text((x*SS,y*SS), label, font=font(px,bold,mono),
                  fill=color, anchor="rm" if right else "lm")
    text(57,62,"MeshTensor",45,bold=True)
    text(1540,66,"SCENE 1.1   /   INSTANCING",21,MINT,mono=True,right=True)
    line(57,118,1540,118)
    line(496,158,496,698)
    line(57,739,1540,739)
    text(58,788,"01    /    trash_bin",28,AMBER,mono=True)
    text(58,844,"1 mesh  ·  424 vertices",23,GRAY)
    text(547,788,"02    /    trash_bin.lid",28,CORAL,mono=True)
    text(547,844,"One edit changes all 12 lids",23,GRAY)
    text(1542,787,"12 ×",45,bold=True,right=True)
    text(1542,844,"instances",23,GRAY,right=True)
    return image.resize((W,H),Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    out=parser.parse_args().destination
    result=render()
    with out.open("xb") as fp:
        result.save(fp,format="PNG",optimize=True)
