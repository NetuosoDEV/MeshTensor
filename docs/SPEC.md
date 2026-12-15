# MeshTensor 1.0 / 1.1 · Binary exchange specification

**Suffix** `.mten` · **magic** `MTEN` · **reference SDK** 0.2.0.
Wire version and SDK version are independent. This experimental format stores
one static indexed triangle mesh (1.0) or shared scene prototypes and affine
instances (1.1), additional named tensors and JSON metadata.
An implementation can inspect a prefix and manifest, then seek directly to a
selected column. Columns do not share prediction state or dictionaries.
A separate [recipe profile](RECIPE.md) lets text models author primitives.

### Compatibility

| File profile | SDK 0.1.0 | SDK 0.2.0 |
|---|---|---|
| MTEN 1.0 · flat mesh | Read and write | Read and write |
| MTEN 1.1 · instanced scene | Rejected | Read and write |

The 1.1 profile is opt-in at the codec level. Existing flat meshes require
no instance table or extra header bytes. Changing compression with `mten repack`
does not change the profile. To create a 1.0 file for an older reader, run
`mten flatten scene.mten flat.mten --geometry-only`. It expands placements
into world-space geometry and omits the instance table, materials, recipes
and custom annotations. Keep the original if those data matter.

## 1. Envelope

All prefix integers are unsigned and little-endian. Offsets are in **bytes**.
Use checked arithmetic; `align(x) = (x + 63) & ~63`.

| Offset | Bytes | Field | Required value |
|---:|---:|---|---|
| 0 | 4 | magic | hex `4d 54 45 4e` |
| 4 | 2 | major | 1 |
| 6 | 2 | minor | 0 for a flat mesh, 1 for an instanced scene |
| 8 | 4 | json_size | 1 … 1,048,576 |
| 12 | 4 | json_crc32 | CRC-32 of the manifest without its padding |
| 16 | 8 | data_start | `align(32 + json_size)`, absolute |
| 24 | 8 | total_size | exact file length |
| 32 | json_size | manifest | one UTF-8 JSON object, no BOM |
| 32 + json_size | 0 … 63 | padding | zero bytes to data_start |
| data_start | variable | columns | ordered as in §3 |

Python layout: `struct.Struct("<4sHHIIQQ")`. Reject every version pair
other than (1, 0) and (1, 1). Use CRC-32/ISO-HDLC, as in
`zlib.crc32(bytes)`; check value
for ASCII `123456789` = `0xcbf43926`. CRC is not authentication.

## 2. Manifest

The root has exactly three keys: `arrays`, `metadata`, `summary`. Reject
duplicate keys at every level, unpaired surrogate code points, nonfinite
numbers, nesting deeper than 32 (root depth 0), and integers outside
[−2⁶³, 2⁶⁴−1]. Numbers with fraction or exponent use finite binary64.
An integer field requires a JSON integer literal, not a Boolean or `1.0`.
The reference writer sorts keys by Unicode code point and uses compact
UTF-8 JSON. Readers do not depend on key order, whitespace, or a particular
decimal rendering.

- **arrays:** object containing 2 … 256 descriptors. Names match the entire
  ASCII pattern `[A-Za-z_][A-Za-z0-9_.-]{0,63}` and are case-sensitive.
- **summary:** exactly `vertices` and `triangles` (integer row counts N, M),
  and `bounds` = `[[xmin,ymin,zmin],[xmax,ymax,zmax]]`. Each min ≤ max.
  Require exact extrema of **all** stored positions promoted to binary64,
  including unused vertices. Signs of zero compare equal for this purpose.
- **metadata:** object. Recommended keys: `name`, `description`, `labels`
  (list of strings), `units` (e.g. `m`), `up_axis` (e.g. `Y`), `handedness`.
  Absence means unknown. Profiles may define additional keys such as `glb`,
  `glb_scene`, `parts`, `recipe` or `scene_recipe`. For application tensors,
  document axis and label conventions explicitly. Strings are inert data,
  not commands or references to resolve.

Each array descriptor has exactly these fields:

| Field | Meaning |
|---|---|
| dtype | One code below, e.g. `<f4` |
| shape | List of 1 … 8 nonnegative integer dimensions |
| offset | Nonnegative integer relative to **data_start**, not to byte zero |
| nbytes | Integer product of dimensions × scalar byte size (decoded) |
| stored_nbytes | Integer encoded length without padding |
| codec | `raw`, `zlib`, `zlib-shuffle` or `zlib-delta32` |
| crc32 | Unsigned 32-bit integer over **decoded** C-order little-endian bytes |

Scalar codes use NumPy `dtype.str` notation:

- `|b1` Boolean; one byte exactly 0 or 1.
- `|u1`, `<u2`, `<u4`, `<u8`: unsigned integers.
- `|i1`, `<i2`, `<i4`, `<i8`: two's complement integers.
- `<f2`, `<f4`, `<f8`: finite IEEE 754 binary16, binary32, binary64.

Each dimension, each tensor's `itemsize × product(max(1, dimension))`, and
the **sum** of all decoded column byte counts must not exceed 2,147,483,647.
The second check also applies to empty tensors, whose strides still need
to be representable. The total excludes the prefix, JSON and alignment
padding; it is not an upper bound on file length or expanded world geometry.
Check all extents before allocating. Implementations may impose smaller
resource budgets and report a budget error.

### Geometry

Use C order (last index moves fastest). The core does not center, rotate,
rescale, weld, reorder, simplify or quantize geometry.

| Name | Shape | Type | Meaning |
|---|---|---|---|
| positions (required) | N × 3 | `<f4` | XYZ; N > 0 |
| indices (required) | M × 3 | `<u4` | zero-based references strictly below N; M ≥ 0 |
| normals | N × 3 | `<f4` | vertex normals |
| uv | N × 2 | `<f4` | primary UV |
| colors | N × 3 or N × 4 | `<f4` | vertex RGB or RGBA |

Face order, winding, seams and even degenerate faces are preserved. The core
does not force a coordinate frame, normal length or color range. Profiles
such as [static GLB](GLB.md) can be stricter. Extra columns follow the same
descriptor rules; their meanings cannot be inferred from shape alone.

### MTEN 1.1 · Instanced scene

The prefix (1, 1) and the reserved marker
`metadata.scene.schema == "mten.scene/1"` MUST occur together. Conversely, the
(1, 0) flat profile MUST NOT claim this marker. A different value in a legacy
user-defined metadata field named `scene` does not create a 1.1 scene. Do not
infer instancing from an arbitrary column name. Unknown wire versions fail.

In 1.1, the geometry columns store a **prototype library**. The summary counts
and bounds describe the concatenated **mesh-local** arrays, not the expanded
world-space scene. Each mesh has its own local origin.
`metadata.scene` contains exactly `schema` and `meshes`. For example:

```json
{
  "schema": "mten.scene/1",
  "meshes": [
    {"id":"trash_bin","vertex_start":0,"vertex_count":424,"face_start":0,"face_count":320}
  ]
}
```

`meshes` is an ordered list of 1 … 4096 objects with exactly the five keys
shown. Each ID is a unique nonblank string (no U+0000…U+001F; ≤256 UTF-8 bytes).
IDs compare exactly, without case folding or Unicode normalization. Starts are
nonnegative integers measured in **rows**, counts are positive integers. Both
partitions start at zero, are contiguous in list order and tile all N positions
and M faces, without gaps, overlaps or trailing rows. Every face index in each
mesh MUST refer to a **global** vertex index in that mesh's own half-open range.
To obtain local indices for one asset, subtract its vertex_start from its face
rows. Spans can be referenced zero, one, or many times.

Two extra descriptors are required; both follow ordinary alignment, CRC,
decoding, and dtype rules. For 1 ≤ K ≤ 1,000,000:

| Name | Shape | Type | Semantics |
|---|---|---|---|
| instance_mesh_ids | [K] | `<u4` | zero-based row in **meshes**, not a string hash |
| instance_transforms | [K,3,4] | `<f4` | row-major local-to-world affine transform |

Rows correspond one-for-one; **row index is the instance number**.
For each row let A denote the leftmost 3×3 matrix, t the last column. The
implicit bottom row is [0,0,0,1]. World XYZ = A × local XYZ + t, with column
vectors. Storage of one ordinary instance is 4 + 48 = 52 decoded bytes, before
padding, descriptors or optional application fields. There are no per-instance
JSON records in this core layer.

All 12 matrix entries are finite. A MUST have nonzero determinant in exact
arithmetic over the represented binary32 values. Near cancellation, use
higher precision or scaled exact integers rather than an absolute epsilon.
A negative determinant is legal. The reference implementation provides
`codec.transform_signs` with an exact fallback for ambiguous signs. Nonsingular
does not guarantee a well-conditioned inverse or representable float32 world
coordinates. The binary profile allows affine shear; GLB export and particular
consumers can impose tighter restrictions with an explicit diagnostic.

For expansion, process rows in instance order. Copy the selected local rows,
transform positions, normalize inverse-transpose normals and, for reflections,
swap the second and third vertex of each face to keep outward winding. For a
prototype with vertex_start V at output offset O, rebase indices as I−V+O in
checked arithmetic. Texture coordinates and colors pass through unchanged.
Tangents follow the transformed direction and flip their handedness on
reflections. For any material or supervision data, apply its declared profile;
never infer interpolation rules from a matching length. **Compute and check
the total expanded size before allocating.** Raw decoded limits do not bound
the size of a flattened scene.

The [GLB profile](GLB.md) optionally uses `metadata.glb_scene` and
`instance_binding_ids` for appearance overrides. The [scene recipe](SCENES.md)
uses `metadata.scene_recipe` and `metadata.scene_mesh_sha256` to retain short
prototype declarations. Neither is required for a 1.1 geometry-only consumer.
The binary limits above do not imply that a bridge or authoring tool can
accept every file of that size. For example, the 0.2 scene recipe compiler
accepts at most 256 prototypes and 100,000 instances.
The recipe JSON schema, binary wire marker and Python package version are
different identifiers; changing an authoring UI does not imply a new wire layout.

## 3. Layout and codecs

Set `cursor = 0`. Iterate descriptors by **ascending ASCII name**, independent
of JSON order. Require `offset == align(cursor)` and only zero bytes from
cursor up to offset. Encoded bytes begin at `data_start + offset`. Advance
`cursor = offset + stored_nbytes`. No footer: `data_start + cursor == total_size`.
Empty arrays have zero lengths, codec `raw` and CRC 0. An empty final column
still starts at its aligned offset; consecutive empty columns may share one.

- **raw:** `stored_nbytes == nbytes`, exactly the CRC input bytes.
- **All compressed codecs:** `0 < stored_nbytes < nbytes`. Exactly one
  zlib-wrapped DEFLATE stream, no preset dictionary, trailing bytes or
  concatenation. Reject truncation, unused bytes, overrun, underrun or stream
  checksum failure. Inflated length must be exactly `nbytes` even before
  reversing transforms. Bound the output during, not after, inflation.
- **zlib:** inflate to final raw bytes.
- **zlib-shuffle:** let `R = shape[0]` and `B = nbytes / R` (row width in
  **bytes**, 2 … 64). For row i and lane j, the inflated byte at `j*R + i`
  becomes the decoded byte at `i*B + j`. This transposes complete row bytes,
  not just bytes within one scalar.
- **zlib-delta32:** legal only for `positions` and `indices`. Unshuffle with
  B=12 first. Reinterpret the result as unsigned little-endian words shaped
  `[R,3]`. For each component independently the first word is absolute; for row
  i > 0 replace word i with the sum of word i and the already decoded word i−1
  modulo 2³². Reinterpret the words in the declared dtype. For positions these
  are **float bit patterns**, never floating-point differences.

For example, a lane `[0xffffffff, 0, 1]` becomes `[0xffffffff, 1, 1]` before
shuffle. Stream block boundaries never reset prediction. Compression does not
alter signed zero or any finite float bits.

### Reference writing policy (not normative)

The writer defaults to raw for mapping. With `compression="zlib"` (CLI
`--compact`), it leaves tensors under 64 bytes raw. Otherwise, it tests
DEFLATE level 4 with shuffling when row width permits, plain DEFLATE otherwise,
and tests delta32 for positions and indices only. It keeps raw storage on
expansion or ties, considering whole-file alignment and manifest size.
Different encoders can choose different valid streams; byte identity across
zlib versions is not guaranteed.

## 4. Verification and access levels

1. **Inspection:** verify prefix, length, header padding, JSON CRC, directory
   layout, declared geometry and summary shape. No column reads. Neither
   the observed bounds nor any tensor content is thereby proved.
2. **Selected read:** in addition, check preceding padding, decode and verify
   each selected column's CRC, float/Boolean values, indices against N, and
   bounds when positions are selected. For 1.1, selected indices also stay in
   their own mesh span, selected `instance_mesh_ids` are below `len(meshes)`, and
   selected `instance_transforms` have nonsingular linear parts. No claim about
   other fields.
3. **Full validation:** repeat for every column. `codec.validate` checks the
   core one column at a time. CLI `validate` additionally checks recognized
   recipe and GLB metadata; these checks may use extra RAM.

`codec.read(path, scene=True)` refuses 1.0 before loading columns; `scene=False`
refuses 1.1, whereas the default accepts both. `codec.read(path, max_bytes=n)`
limits the sum of the selected decoded lengths, including mapped columns.
`codec.validate(path, max_bytes=n)` applies the limit to **all** decoded
columns. Both check the budget before touching column data. The budget
excludes parser objects, temporary buffers and any later expansion; it is
**not** a process memory limit.

A verified raw mapping still touches selected pages. Use `verify=False` only
for immutable files already verified. Never truncate a file with active
mappings. The format offers column-level access, not arbitrary row-level
access inside a compressed stream.

## 5. Test vector

[triangle.mten](../examples/triangle.mten) is an independently constructed
484-byte raw example, SHA-256:
`841a34c057dabc2c92e7c3423a280259da4fecf1e020d8863b6c07d2637cd37c`.
See [construction and compressed profiles](../tests/test_validation_wire.py)
and [reference reader/writer](../meshtensor/codec.py).

[street.mten](../examples/street.mten) is the generated scene demonstration,
not an independent conformance vector. Independent layouts and probe cases
live in [test_audit_wire.py](../tests/test_audit_wire.py). For a readable
walkthrough of transforms see [the scene guide](SCENES.md).
