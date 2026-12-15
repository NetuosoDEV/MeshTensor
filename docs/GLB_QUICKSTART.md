# One mesh, twelve lids: a three-command GLB round trip

Change the lid color on every bin in [this street](../examples/street.glb) by
editing one prototype. Run these commands from a fresh checkout in a POSIX
shell with Python 3.10+ and NumPy 1.24+ available. No model download, GPU or
Python package installation is needed if NumPy is already installed.

```sh
python -m meshtensor pack examples/street.glb bins.mten --compact
python -m meshtensor edit bins.mten red.mten --mesh trash_bin --part lid --set '{"color":"#FF564D"}' --compact
python -m meshtensor unpack red.mten red.glb --nodes
```

Open **`red.glb`** in a glTF 2.0 viewer with vertex colors. All 12 lids should
be red, with the same 12 placements as before. The street contains one shared
mesh: 424 unique vertices and 320 triangles. The edit changes 24 vertex colors
in the prototype, equivalent to 288 in an expanded mesh. The input file stays
untouched. If a destination already exists, choose a fresh name.

![Original prototype on the left; 12 placements with red lids on the right](../examples/street.png)

The road is a backdrop in the [preview generator](../examples/street_preview.py),
not extra geometry in the GLB.

**Why does the middle command work?** This example embeds a verified
[recipe for the street](../examples/street.json), including the part named
`lid`. Arbitrary GLBs normally have no such recipe. For one of your own files,
replace the input in the first command, skip the edit, and use `bins.mten`
instead of `red.mten` in the third. Omit `--nodes` for automatic export, so
the command also works for a single static mesh.

## Compatibility at a glance

| Use case | Behavior |
| --- | --- |
| Static GLB 2.0 | One embedded buffer, triangle primitives, indexed or non-indexed. Default: MTEN 1.0 for a single mesh node; 1.1 for multiple mesh nodes, GPU instances or a marked MeshTensor scene. |
| Shared geometry | One local prototype for identical ordered primitive accessor references. Material variants can reference the same geometry. No approximate matching or automatic vertex welding. |
| Placement | Right-handed, Y-up, metres. Matrices or translation/rotation/scale, hierarchy and reflections. World transforms stored as float32. |
| Vertex attributes | Positions, normals, one UV set, RGB/RGBA colors and tangents. The supported attribute layout must match across primitives. |
| Appearance | Core PBR, embedded JPEG/PNG and declared `KHR_materials_clearcoat`, `KHR_materials_unlit`, `KHR_texture_transform` using UV set 0. |
| Viewer compatibility | `--nodes` emits ordinary shared-mesh nodes. For anonymous placements, `--gpu-instancing` can batch consecutive matching bindings. The viewer must then support `EXT_mesh_gpu_instancing`. These switches are for MTEN 1.1 scenes only. |

Use **`pack --scene`** to keep the local mesh and placement even for a single
node. Use **`pack --flat`** only if you want world-space vertex copies; direct
flat import of GPU instancing is unsupported. The default importer rejects
animation, skins, morph targets, sparse accessors, Draco, meshopt, external
resources and unsupported extensions. It does not fetch URIs. An explicit
`--geometry-only` import can omit appearance data; inspect the returned
`omitted` list. Export rejects unsupported ML tensors instead of dropping them.

The original container bytes, renderer output, editable graph and arbitrary
third-party metadata are not guaranteed to survive conversion. Keep your
source file. See [detailed profile and limits (Russian)](GLB.md),
[wire specification](SPEC.md) and [verification notes (Russian)](REVIEW_GLB.md).

## Example provenance

- [Street](../examples/street.glb) and [Relay](../examples/relay.glb) are
  generated from project recipes. Street uses [street.json](../examples/street.json);
  Relay uses [relay.json](../meshtensor/relay.json). Neither GLB embeds a
  third-party model or image.
- The optional [Metal-Rough Spheres (textureless) sample](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/MetalRoughSpheresNoTextures)
  used for benchmark comparisons is not needed for this guide or included in
  the repository. The [model's license file](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/MetalRoughSpheresNoTextures/LICENSE.md)
  identifies the GLB as [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/).
  [Upstream credits](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/MetalRoughSpheresNoTextures/metadata.json)
  list Krill Gavrilov (2019) and generation with Draw Harness and Open CASCADE
  Technology. Upstream metadocumentation is separately licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); logos and
  trademarks are excluded.
