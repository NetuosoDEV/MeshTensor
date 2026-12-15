# Reader conformance

Use the [wire specification](SPEC.md) for the format contract. This page
gives known bytes and independent fixtures for testing an implementation.
For release and cross-module checks, see the [audit](AUDIT.md).

## Start with one triangle

[triangle.mten](../examples/triangle.mten) was constructed without the
MeshTensor writer. It has one face `(0, 1, 2)`, three vertices
`(0, 0, -0.0)`, `(1, 0, 0)`, `(0, 1, 0)`, and metadata `{"name":"△"}`.
The whole file is **484 bytes**. Its SHA-256 is
`841a34c057dabc2c92e7c3423a280259da4fecf1e020d8863b6c07d2637cd37c`.

| Byte range, end exclusive | Contents |
|:--|:--|
| [0, 32) | Little-endian `<4sHHIIQQ`: `MTEN`, 1, 0, 347, 3475258454, 384, 484 |
| [32, 379) | 347 UTF-8 JSON bytes; CRC32 3475258454 |
| [379, 384) | Five zero bytes |
| [384, 396) | `indices`: three uint32 values; CRC32 494276218 |
| [396, 448) | 52 zero bytes |
| [448, 484) | `positions`: nine float32 values; CRC32 629752124 |

Column offsets in JSON are relative to **384**, not to the file start.
At absolute byte 456 the word is `0x80000000` (negative zero). Comparing
numerical coordinates alone would miss loss of the sign bit.

This check reads only the fixed example. It uses the Python standard
library, not the package under test. It is **not** a general-purpose reader.

```python
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
from zlib import crc32
import json

b = Path("examples/triangle.mten").read_bytes()
assert len(b) == 484
assert sha256(b).hexdigest() == "841a34c057dabc2c92e7c3423a280259da4fecf1e020d8863b6c07d2637cd37c"
magic, major, minor, size, crc, base, total = unpack_from("<4sHHIIQQ", b)
assert (magic, major, minor, size, base, total) == (b"MTEN", 1, 0, 347, 384, 484)
manifest = b[32:32 + size]
assert crc32(manifest) == crc == 3475258454
assert b[379:384] == bytes(5) and b[396:448] == bytes(52)
doc = json.loads(manifest)
assert doc["metadata"] == {"name": "△"}
for name in ("indices", "positions"):
    col = doc["arrays"][name]
    start = base + col["offset"]
    assert col["codec"] == "raw" and start % 64 == 0
    assert crc32(b[start:start + col["nbytes"]]) == col["crc32"]
assert unpack_from("<3I", b, 384) == (0, 1, 2)
assert unpack_from("<9f", b, 448) == (0, 0, 0, 1, 0, 0, 0, 1, 0)
assert unpack_from("<I", b, 456)[0] == 0x80000000
```

## Add more cases

From the checkout root with NumPy installed:

```sh
python -m unittest tests.test_validation_wire tests.test_validation_glb -v
python -m unittest tests.test_audit_wire tests.test_audit_scene -v
python -m meshtensor validate examples/triangle.mten
python -m meshtensor info examples/street.mten --full
```

- [Static vectors](../tests/test_validation_wire.py) cover raw, zlib,
  byte shuffle and delta32, then compare 24 deterministic inputs in two
  writer modes. They cover all 12 scalar types, empty faces, strided views,
  signed zero and subnormal values. Delta32 accumulates **bit patterns**
  per component modulo 2³², not float32 values. The checksum applies to
  decoded bytes. Different zlib versions need not emit identical streams.
- [Scene vectors](../tests/test_audit_wire.py) supply a hand-assembled 1.1
  directory with noncanonical whitespace and key order. Two distinct
  triangles are placed in an order different from storage. The tests
  separate checksum failures from valid-checksum files with incorrect
  references, profile, shape or data. They also exercise a static 1.0 file
  whose custom annotation is named `scene` but lacks the reserved schema.
- [Static interchange](../tests/test_validation_glb.py) builds a GLB with
  a translated node, 32-byte vertex stride, normalized uint16 UV,
  normalized uint8 RGBA and uint16 indices. A separate small decoder
  checks export. Surface samples are compared against barycentric
  interpolation; a second graph tests index rebasing.
- [Scene interchange](../tests/test_audit_scene.py) tests shared accessors
  with distinct material bindings, nested transforms, reflections and
  world-space normals. It verifies exported matrices independently of
  the package's GLB loader.

## What a passing check means

`info` reads the directory. A projected read checks only requested data.
Use `validate` for whole-file checks. Nonempty raw columns can be read-only
memory maps; compressed ones require decoded storage. Opening a map is
not the same as touching all pages.

Lossless storage refers to supported **MTEN tensors**. For GLB the tests
cover the [supported static profile](GLB.md), not a byte-for-byte copy
of an arbitrary source file or renderer output. The model-facing summary
is capped in UTF-8 bytes, not tokens; it is not evidence of training quality.
