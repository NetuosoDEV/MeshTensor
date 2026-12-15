"""MeshTensor CLI: JSON on stdout, diagnostics on stderr."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import __version__


def _destination(p):
    p.add_argument("destination", type=Path)
    p.add_argument("--force", action="store_true", help="replace an existing output file")


def _compression(p):
    p.add_argument("--compact", action="store_true",
                   help="choose lossless compression per column instead of raw storage")


def _parser():
    p = argparse.ArgumentParser(prog="mten", description="MeshTensor shared scenes and static meshes for AI.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    q = sub.add_parser("demo", help="write the bundled robot as .mten")
    _destination(q)
    _compression(q)

    q.add_argument("--scene", action="store_true", help="draw the street of shared bins instead")
    q.add_argument("--count", type=int, help="number of bins (with --scene; default 12)")

    q = sub.add_parser("build", help="compile a JSON mesh or scene recipe to .mten")
    q.add_argument("source", type=Path)
    _destination(q)
    _compression(q)

    q = sub.add_parser("source", help="extract a verified embedded recipe, if present")
    q.add_argument("source", type=Path)
    _destination(q)

    q.add_argument("--mesh", help="extract a single named prototype from a scene")

    q = sub.add_parser("edit", help="change one shared asset or placement in a verified recipe")
    q.add_argument("source", type=Path)
    _destination(q)
    _compression(q)
    q.add_argument("--part", help="exact part ID")
    target = q.add_mutually_exclusive_group()
    target.add_argument("--mesh", help="scene asset ID shared by its placements")
    target.add_argument("--instance", type=int, help="zero-based placement index")
    action = q.add_mutually_exclusive_group(required=True)
    action.add_argument("--set", dest="patch", help='JSON object, e.g. {"color":"#FF5522"}')
    action.add_argument("--replace", type=Path, help="full mesh recipe for --mesh")

    q = sub.add_parser("parts", help="list named part spans from metadata or select one part")
    q.add_argument("source", type=Path)
    q.add_argument("--part", help="exact part id")
    q.add_argument("--mesh", help="scene mesh ID")

    q = sub.add_parser("instances", help="read a page of placements without loading geometry")
    q.add_argument("source", type=Path)
    q.add_argument("--offset", type=int, default=0)
    q.add_argument("--limit", type=int, default=16, help="1..256")

    q = sub.add_parser("pack", help="import static GLB into .mten")
    q.add_argument("source", type=Path)
    _destination(q)
    _compression(q)
    mode = q.add_mutually_exclusive_group()
    mode.add_argument("--scene", action="store_true", help="force the 1.1 scene profile")
    mode.add_argument("--flat", action="store_true", help="force legacy 1.0 world-space geometry")
    q.add_argument("--geometry-only", action="store_true",
                   help="allow the GLB bridge to omit assets; check the omissions")
    q.add_argument("--name", help="set semantic name")
    q.add_argument("--description", help="set semantic description")
    q.add_argument("--label", action="append", help="set semantic labels; repeat for each")

    q = sub.add_parser("unpack", help="export supported static mesh data to GLB")
    q.add_argument("source", type=Path)
    _destination(q)
    gpu = q.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-instancing", action="store_true", help="request EXT_mesh_gpu_instancing")
    gpu.add_argument("--nodes", action="store_true", help="use individual GLB nodes for placements")
    q = sub.add_parser("flatten", help="write only world-space geometry as MTEN 1.0")
    q.add_argument("source", type=Path)
    _destination(q)
    _compression(q)
    q.add_argument("--geometry-only", action="store_true", required=True,
                   help="required: explicitly drop materials, labels and scene provenance")
    q.add_argument("--max-mib", type=int, default=256, help="maximum expanded tensor size in MiB")

    q = sub.add_parser("repack", help="rewrite losslessly; output is raw by default")
    q.add_argument("source", type=Path)
    _destination(q)
    _compression(q)
    q = sub.add_parser("info", help="show a bounded JSON summary without decoding arrays")
    q.add_argument("source", type=Path)
    q.add_argument("--full", action="store_true", help="show complete wire manifest")
    q = sub.add_parser("sketch", help="three approximate ASCII depth maps from surface samples")
    q.add_argument("source", type=Path)
    q.add_argument("--max-mib", type=int, default=256, help="scene expansion limit in MiB")
    q.add_argument("--resolution", default=20, type=int, help="grid edge from 8 to 24")
    q = sub.add_parser("validate", help="verify all checksums and typed geometry")
    q.add_argument("source", type=Path)
    q.add_argument("--max-mib", type=int, help="reject larger decoded tensor totals")
    q = sub.add_parser("sample", help="sample surface points to a NumPy .npy file")
    q.add_argument("source", type=Path)
    _destination(q)
    q.add_argument("--count", type=int, required=True)
    q.add_argument("--max-mib", type=int, default=256, help="scene expansion limit in MiB")
    q.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("column", help="export one selected column to a NumPy .npy file")
    q.add_argument("source", type=Path)
    q.add_argument("field")
    _destination(q)
    return p


def _preflight(args):
    dst = getattr(args, "destination", None)
    if dst is None:
        return
    for key in ("source", "replace"):
        src = getattr(args, key, None)
        if src is not None and (src.resolve() == dst.resolve() or (dst.exists() and dst.samefile(src))):
            raise ValueError("source and destination must be different files")
    if dst.is_dir():
        raise IsADirectoryError(f"output is a directory: {dst}")
    if os.path.lexists(dst) and not args.force:
        raise FileExistsError(f"output exists: {dst} (use --force to replace)")


@contextmanager
def _atomic(dst, force):
    # Keep old results if conversion fails. Same directory means the replacement
    # stays on the same filesystem; link without replacement closes the race
    # between the no-clobber check and publication.
    with tempfile.TemporaryDirectory(prefix=".mten-", dir=dst.parent) as tmp:
        output = Path(tmp) / dst.name
        yield output
        if force:
            os.replace(output, dst)
        else:
            os.link(output, dst)


def _write_mten(args, arrays, meta):
    from . import codec
    with _atomic(args.destination, args.force) as temp:
        codec.write(temp, arrays, meta, compression="zlib" if args.compact else "none")
        status = codec.inspect(temp)
    result = {"path": str(args.destination), "bytes": args.destination.stat().st_size,
              "vertices": status["summary"]["vertices"], "triangles": status["summary"]["triangles"],
              "storage": {n: item["codec"] for n, item in status["arrays"].items()}}
    if codec.is_scene(meta):
        result.update(unique_meshes=len(meta["scene"]["meshes"]),
                      instances=len(arrays["instance_mesh_ids"]), bounds_space="mesh_local")
    profile = "glb_scene" if codec.is_scene(meta) else "glb"
    if isinstance(meta.get(profile), dict):
        result["omitted"] = meta[profile].get("omitted", [])
    return result


def _parts(args, metadata):
    from . import codec, recipe
    if codec.is_scene(metadata):
        meshes = metadata["scene"]["meshes"]
        if args.mesh is None:
            if args.part is not None:
                raise ValueError("select --mesh before selecting a part")
            return {"meshes": meshes}
        table = next((row for row in meshes if row["id"] == args.mesh), None)
        if table is None:
            raise ValueError("unknown mesh ID")
        library = metadata.get("scene_recipe")
        source = library.get("meshes") if isinstance(library, dict) else None
        if not isinstance(source, dict) or args.mesh not in source:
            if args.part is not None:
                raise ValueError("this asset has no part declarations")
            return {"mesh": table}
        # Only the selected asset is compiled. Its offsets are mesh-local.
        _, metadata = recipe.compile_recipe(source[args.mesh])
        result = {"mesh": table, "offset_space": "mesh_local"}
    else:
        if args.mesh is not None:
            raise ValueError("--mesh requires a scene")
        result = {}
    spans = metadata.get("parts", [])
    if not isinstance(spans, list) or not all(isinstance(p, dict) for p in spans):
        raise ValueError("invalid part table")
    if args.part is None:
        return {**result, "parts": spans}
    matches = [p for p in spans if p.get("id") == args.part]
    if len(matches) != 1:
        raise ValueError("unknown or ambiguous part id")
    result["span"] = matches[0]
    src = metadata.get("recipe")
    if isinstance(src, dict) and isinstance(src.get("parts"), list):
        for part in src["parts"]:
            if isinstance(part, dict) and part.get("id") == args.part:
                result["declaration"] = part
                break
    return result


def _edit(args, arrays, metadata):
    from . import codec, recipe, scene
    if args.replace is not None:
        if args.mesh is None or args.part is not None:
            raise ValueError("--replace requires --mesh and no --part")
        return scene.replace_asset(arrays, metadata, args.mesh, recipe.read_recipe(args.replace))
    patch = recipe.read_patch(args.patch)
    if args.instance is not None:
        if args.part is not None:
            raise ValueError("edit a placement or a part, not both")
        return scene.edit_instance(arrays, metadata, args.instance, patch)
    if args.part is None:
        raise ValueError("part edits require --part")
    if codec.is_scene(metadata):
        if args.mesh is None:
            raise ValueError("select --mesh to edit a shared scene asset")
        return scene.edit_asset(arrays, metadata, args.mesh, args.part, patch)
    if args.mesh is not None:
        raise ValueError("--mesh requires a scene")
    return recipe.edit_part(arrays, metadata, args.part, patch)


def _validate(source, max_bytes=None):
    from . import codec, glb, recipe, scene
    manifest = codec.inspect(source)
    md = manifest["metadata"]
    if codec.is_scene(md):
        if {"glb", "recipe_mesh_sha256"}.intersection(md):
            raise ValueError("flat mesh profile declared on an instanced scene")
        if {"glb_scene", "scene_recipe", "scene_mesh_sha256"}.intersection(md):
            arrays, metadata = codec.read(source, scene=True, max_bytes=max_bytes)
            if "glb_scene" in metadata:
                glb.validate_glb_scene_metadata(arrays, metadata, allow_extra_columns=True)
            if {"scene_recipe", "scene_mesh_sha256"}.intersection(metadata):
                scene.validate_recipe(arrays, metadata)
        else:
            codec.validate(source, max_bytes=max_bytes)
        extra = {"unique_meshes": len(md["scene"]["meshes"]),
                 "instances": manifest["arrays"]["instance_mesh_ids"]["shape"][0]}
    else:
        if {"glb", "recipe_mesh_sha256"}.intersection(md):
            arrays, metadata = codec.read(source, scene=False, max_bytes=max_bytes)
            if "glb" in metadata:
                glb.validate_glb_metadata(arrays, metadata, allow_extra_columns=True)
            if "recipe_mesh_sha256" in metadata:
                recipe.extract_recipe(arrays, metadata)
        else:
            codec.validate(source, max_bytes=max_bytes)
        extra = {}
    return {"valid": True, "vertices": manifest["summary"]["vertices"],
            "triangles": manifest["summary"]["triangles"],
            "columns": len(manifest["arrays"]), **extra}


def _budget(args):
    if not 1 <= args.max_mib <= 2048:
        raise ValueError("--max-mib must be in 1..2048")
    return args.max_mib << 20


def _world(args):
    from . import codec, ml
    budget = _budget(args)
    if codec.is_scene(codec.inspect(args.source)["metadata"]):
        return ml.load_scene(args.source, flatten=True, max_bytes=budget)
    return ml.load_mesh(args.source)


def _flatten(args):
    from . import codec, ml
    manifest = codec.inspect(args.source)
    if not codec.is_scene(manifest["metadata"]):
        raise ValueError("flatten expects a scene")
    fields = manifest["arrays"]
    attrs = tuple(key for key in ("normals", "uv", "colors", "tangents") if key in fields)
    flat = ml.load_scene(args.source, attributes=attrs, flatten=True, max_bytes=_budget(args))
    if len(flat["positions"]) >= 2**32:
        raise ValueError("too many vertices for uint32")
    arrays = {k: flat[k] for k in ("positions", *attrs)}
    arrays["indices"] = flat["indices"].astype("<u4")
    metadata = manifest["metadata"]
    keep = {k: metadata[k] for k in ("units", "up_axis", "handedness", "name") if k in metadata}
    report = _write_mten(args, arrays, keep)
    report["omitted_columns"] = sorted(set(fields) - set(arrays))
    report["omitted_metadata"] = sorted(set(metadata) - set(keep))
    return report



def run(args):
    from . import codec
    _preflight(args)
    command = args.command
    if command == "info":
        if args.full:
            return codec.inspect(args.source)
        from .ml import inspect_summary
        return inspect_summary(args.source)
    if command in ("demo", "build"):
        from . import recipe, scene
        if command == "demo":
            if args.count is not None and not args.scene:
                raise ValueError("--count requires --scene")
            src = (scene.street(12 if args.count is None else args.count)
                   if args.scene else recipe.read_recipe())
        else:
            src = scene.read_source(args.source)
        method = scene.compile_scene if src.get("schema") == scene.SCHEMA else recipe.compile_recipe
        return _write_mten(args, *method(src))
    if command == "instances":
        from . import scene
        arrays, metadata = codec.read(args.source, fields=scene._INSTANCE_FIELDS, scene=True)
        return scene.records(arrays, metadata, offset=args.offset, limit=args.limit)
    if command == "parts":
        return _parts(args, codec.inspect(args.source)["metadata"])
    if command == "edit":
        return _write_mten(args, *_edit(args, *codec.read(args.source)))
    if command == "pack":
        from . import glb
        method = glb.read_glb_scene if args.scene else glb.read_glb if args.flat else glb.read_glb_auto
        arrays, metadata = method(args.source, geometry_only=args.geometry_only)
        for key in ("name", "description"):
            if getattr(args, key) is not None:
                metadata[key] = getattr(args, key)
        if args.label:
            metadata["labels"] = args.label
        return _write_mten(args, arrays, metadata)
    if command == "repack":
        arrays, metadata = codec.read(args.source)
        return _write_mten(args, arrays, metadata)
    if command == "sketch":
        from .sketch import sketch
        if not 8 <= args.resolution <= 24:
            raise ValueError("resolution must be an integer from 8 to 24")
        return sketch(_world(args), resolution=args.resolution)
    if command == "flatten":
        return _flatten(args)
    if command == "validate":
        return _validate(args.source, None if args.max_mib is None else _budget(args))
    if command == "unpack":
        from . import glb
        arrays, metadata = codec.read(args.source)
        with _atomic(args.destination, args.force) as temp:
            if codec.is_scene(metadata):
                gpu = True if args.gpu_instancing else False if args.nodes else None
                glb.write_glb_scene(temp, arrays, metadata, gpu_instancing=gpu)
            elif args.gpu_instancing or args.nodes:
                raise ValueError("--gpu-instancing and --nodes require a scene")
            else:
                glb.write_glb(temp, arrays, metadata)
        return {"path": str(args.destination), "bytes": args.destination.stat().st_size}
    if command == "source":
        from . import recipe, scene
        arrays, metadata = codec.read(args.source)
        if codec.is_scene(metadata):
            src = (scene.extract_asset(arrays, metadata, args.mesh) if args.mesh is not None
                   else scene.extract_scene(arrays, metadata))
        elif args.mesh is not None:
            raise ValueError("--mesh requires a scene")
        else:
            src = recipe.extract_recipe(arrays, metadata)
        with _atomic(args.destination, args.force) as temp:
            temp.write_text(json.dumps(src, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":"), allow_nan=False), encoding="utf-8")
        stats = {k: len(src[k]) for k in ("parts","meshes","instances") if k in src}
        return {"path": str(args.destination), **stats}
    if command in ("sample", "column"):
        if command == "sample":
            from .ml import sample_surface
            if not 1 <= args.count <= 1_000_000 or not 0 <= args.seed < 2**64:
                raise ValueError("count must be 1–1000000 and seed an unsigned 64-bit integer")
            value = sample_surface(_world(args), args.count, seed=args.seed)
        else:
            arrays, _ = codec.read(args.source, fields=[args.field])
            value = arrays[args.field]
        with _atomic(args.destination, args.force) as temp:
            with temp.open("wb") as stream:
                np.save(stream, value, allow_pickle=False)
        return {"path": str(args.destination), "dtype": value.dtype.str,
                "shape": list(value.shape)}
    raise ValueError("unsupported command")


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError, MemoryError) as exc:
        print(f"mten: {str(exc) or type(exc).__name__}", file=sys.stderr)
        return 2
    return 0
