"""Core integration and regression cases, including tiny simulated I/O chunks."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from meshtensor import codec


def mesh():
    # Wrap every few vertices; a delta-based codec must preserve the order.
    return {
        "positions": np.arange(3 * 2048, dtype="<f4").reshape(-1, 3),
        "indices": (np.arange(3 * 4000, dtype="<u4") % 2048).reshape(-1, 3),
    }


def replace_last_column(path, encoded, coding="zlib"):
    """Put a custom stream into the final field; all outer lengths are correct."""
    data = path.read_bytes()
    prefix = struct.Struct("<4sHHIIQQ")
    _, _, _, size, _, start, _ = prefix.unpack_from(data)
    doc = json.loads(data[32:32 + size])
    desc = doc["arrays"][max(doc["arrays"])]
    body = data[start:start + desc["offset"]] + encoded
    desc.update(codec=coding, stored_nbytes=len(encoded))
    manifest = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    first = (len(manifest) + 32 + 63) & ~63
    new = prefix.pack(b"MTEN", 1, 0, len(manifest), zlib.crc32(manifest), first,
                      first + len(body))
    path.write_bytes((new + manifest).ljust(first, b"\0") + body)


class CodecTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "mesh.mten"

    def test_raw_maps_are_read_only_and_keep_their_lifetime(self):
        arrays = mesh()
        codec.write(self.path, arrays, {"label": "космос"})
        mapped, meta = codec.read(self.path, fields=["positions"])
        self.assertEqual(meta["label"], "космос")
        col = mapped.pop("positions")
        self.assertIsInstance(col, np.memmap)
        self.assertEqual(col.offset % 64, 0)
        with self.assertRaises(ValueError):
            col[0] = 9
        view = col[-3:, :]
        del col
        np.testing.assert_array_equal(view, arrays["positions"][-3:])
        copied, _ = codec.read(self.path, mmap=False)
        self.assertTrue(copied["positions"].flags.writeable)
        copied["positions"][:] = -10
        self.assertFalse(np.shares_memory(view, copied["positions"]))
        np.testing.assert_array_equal(view, arrays["positions"][-3:])
        del view

    def test_mixed_columns_eager_selective_and_lazy(self):
        rng = np.random.default_rng(142)
        arrays = mesh()
        arrays["image"] = rng.integers(256, size=512, dtype=np.uint8)
        arrays["bitmask"] = np.zeros((4, 256), dtype=bool)
        arrays["class_id"] = np.zeros((2048, 1), dtype=np.int16)
        arrays["empty"] = np.empty((1, 0, 3), dtype=np.float16)
        meta = {"tags": ["объект", "家"], "properties": {"is_static": True}}
        codec.write(self.path, arrays, meta, compression="zlib")
        first = self.path.read_bytes()
        codec.write(self.path, dict(reversed(list(arrays.items()))), meta,
                    compression="zlib")
        self.assertEqual(first, self.path.read_bytes())
        manifest = codec.inspect(self.path)
        self.assertEqual({d["codec"] for d in manifest["arrays"].values()},
                         {"raw", "zlib", "zlib-shuffle", "zlib-delta32"})
        for mapped in (True, False):
            decoded, decoded_meta = codec.read(self.path, mmap=mapped)
            self.assertEqual(meta, decoded_meta)
            self.assertEqual(set(decoded), set(arrays))
            for name, original in arrays.items():
                self.assertEqual(decoded[name].tobytes(), original.tobytes())
            self.assertEqual(isinstance(decoded["image"], np.memmap), mapped)
            del decoded
        with patch.object(codec, "_inflate", side_effect=AssertionError("touched data")):
            self.assertEqual(codec.inspect(self.path), manifest)
            self.assertEqual(codec.read(self.path, fields=[]), ({}, meta))
            selected, _ = codec.read(self.path, fields=("image",))
            self.assertEqual(set(selected), {"image"})
            del selected
        for bad in ("positions", ["misspelled"], [1], [["bad"]]):
            with self.assertRaises(codec.MeshTensorError):
                codec.read(self.path, fields=bad)

    def test_chunk_boundary_deltas_and_bit_patterns(self):
        arrays = mesh()
        positions = arrays["positions"]
        positions[0] = [-0., 1e-40, -1e-40]
        positions[::123, 1] *= -1
        positions[:, 2] = np.finfo("<f4").max
        arrays["aux"] = np.arange(2048, dtype="<u4").reshape(-1, 2, 2)
        arrays["preview"] = np.arange(16384, dtype="u1")
        before = {k: v.tobytes() for k, v in arrays.items()}
        codec.write(self.path, arrays, compression="zlib")
        disk = self.path.read_bytes()
        # A non-row-aligned buffer catches both inter-block prediction and
        # decompression blocks that cross byte-plane boundaries.
        with patch.object(codec, "_CHUNK", 113):
            codec.write(self.path, arrays, compression="zlib")
            self.assertEqual(disk, self.path.read_bytes())
            codec.validate(self.path)
            decoded, _ = codec.read(self.path)
            self.assertEqual({k: v.tobytes() for k, v in decoded.items()}, before)
            self.assertEqual({k: v.tobytes() for k, v in arrays.items()}, before)
            del decoded

    def test_compact_fallback_accounts_for_header_cap_and_alignment(self):
        # The 64-byte middle column packs well but still occupies one block.
        arrays = {"positions": np.ones((3, 3), "f4"),
                  "indices": np.zeros((1, 3), "u4"),
                  "aux": np.zeros((4, 4), "f4")}
        for n in (0, 8, 16, 26, 64):
            meta = {"a": "#" * n}
            codec.write(self.path, arrays, meta)
            raw = self.path.read_bytes()
            codec.write(self.path, arrays, meta, compression="zlib")
            self.assertEqual(self.path.read_bytes(), raw)
        size = struct.unpack_from("<I", raw, 8)[0]
        meta["a"] += "#" * ((1 << 20) - size)
        codec.write(self.path, arrays, meta, compression="zlib")
        self.assertEqual(codec.inspect(self.path)["metadata"], meta)
        self.assertEqual(struct.unpack_from("<I", self.path.read_bytes(), 8)[0], 1 << 20)
        meta["a"] += "#"
        with self.assertRaises(codec.MeshTensorError):
            codec.write(self.path, arrays, meta, compression="zlib")

    def test_incorrect_deflate_streams_never_succeed_even_on_trusted_read(self):
        arrays = mesh()
        codec.write(self.path, arrays, compression="none")
        raw = arrays["positions"].tobytes()
        valid = zlib.compress(raw)
        replace_last_column(self.path, valid)
        codec.validate(self.path)
        for broken in (valid[:-1], valid + b"x", valid + zlib.compress(b""),
                       zlib.compress(raw[:-1]), zlib.compress(raw + b"x"),
                       b"not a zlib stream"):
            with self.subTest(length=len(broken)):
                replace_last_column(self.path, broken)
                with self.assertRaises(codec.MeshTensorError):
                    codec.read(self.path, verify=False)

    def test_optional_fields_require_explicit_types_and_finite_values(self):
        wrong = [
            {"indices": np.zeros((1, 3), dtype=np.float32)},
            {"positions": np.zeros((2, 3), dtype=np.float64)},
            {"mask": np.ma.array([1, 2], mask=[True, False])},
            {"bits": np.array([2], dtype="u1").view("?")},
            {"other": np.array(["string"])},
            {"other": np.array([None])},
            {"ragged": [[1, 2], [3]]},
            {"other": np.ones(2, dtype=np.dtype("u1", metadata={"units": "cm"}))},
            {"feature": np.array([float("nan")])},
            {"face/range": np.arange(3)},
        ]
        for extra in wrong:
            with self.subTest(field=next(iter(extra))):
                with self.assertRaises(codec.MeshTensorError):
                    codec.write(self.path, {**mesh(), **extra})
        cyclic = {}
        cyclic["self"] = cyclic
        for bad in (cyclic, {1: "key"}, [1], {"tags": {"ok", "not JSON"}}, {"x": "\ud800"}):
            with self.assertRaises(codec.MeshTensorError):
                codec.write(self.path, mesh(), bad)

    def test_repeated_metadata_rejected_before_materialization(self):
        meta = {"labels": ["x" * 65536] * 17}
        with patch.object(codec.json, "dumps", side_effect=AssertionError("materialized")):
            with self.assertRaisesRegex(codec.MeshTensorError, "manifest exceeds"):
                codec.write(self.path, mesh(), meta)

    def test_padding_and_type_preservation_for_empty_fields(self):
        arrays = mesh()
        arrays.update(indices=np.empty((0, 3), dtype=">u4"),
                      z=np.empty((0, 9), dtype=">f8"),
                      zz=np.empty((5, 2, 0), dtype=np.int8))
        codec.write(self.path, arrays, compression="zlib")
        codec.validate(self.path)
        actual, _ = codec.read(self.path)
        for k, v in arrays.items():
            self.assertEqual(v.shape, actual[k].shape)
            self.assertEqual(actual[k].dtype.str, v.dtype.newbyteorder("<").str)
        del actual

    def test_failed_replace_preserves_existing_file_and_leaves_no_stage(self):
        self.path.write_bytes(b"original")
        with patch.object(codec.os, "replace", side_effect=OSError("mock failed replace")):
            with self.assertRaises(OSError):
                codec.write(self.path, mesh(), compression="zlib")
        self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
