"""Small independent exchange fixture: no MeshTensor code constructs the source GLB.

A deliberately narrow glTF 2.0 profile, not a general-purpose glTF validator.
See the glTF specification, Accessor Data Alignment and Binary glTF Layout.
"""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np


def interleaved_glb():
    # One static triangle; normalized UV and COLOR_0 share a 32-byte record with
    # FLOAT positions and normals. The index view has a two-byte BIN tail pad.
    records = [
        (0, 0, 0, 0, 0, 1,     0,     0, 255,   0,   0, 255),
        (1, 0, 0, 0, 0, 1, 65535,     0,   0, 128,   0, 255),
        (0, 1, 0, 0, 0, 1,     0, 32768,   0,   0, 255, 128),
    ]
    raw = b"".join(struct.pack("<6f2H4B", *r) for r in records)
    raw += struct.pack("<3H", 0, 1, 2)
    obj = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": [2, -1, 4]}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "COLOR_0": 3},
            "indices": 4, "mode": 4,
        }]}],
        "buffers": [{"byteLength": len(raw)}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 96, "byteStride": 32, "target": 34962},
            {"buffer": 0, "byteOffset": 96, "byteLength": 6, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 0, "componentType": 5126, "count": 3,
             "type": "VEC3", "byteOffset": 12},
            {"bufferView": 0, "componentType": 5123, "count": 3,
             "type": "VEC2", "byteOffset": 24, "normalized": True},
            {"bufferView": 0, "componentType": 5121, "count": 3,
             "type": "VEC4", "byteOffset": 28, "normalized": True},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    doc = json.dumps(obj, separators=(",", ":")).encode("ascii")
    doc += b" " * (-len(doc) % 4)
    raw += bytes(-len(raw) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(doc) + len(raw))
            + struct.pack("<I4s", len(doc), b"JSON") + doc
            + struct.pack("<I4s", len(raw), b"BIN\x00") + raw)


def _accessor(doc, binary, index):
    """Decode just the component types and shapes needed in this exchange."""
    spec = doc["accessors"][index]
    view = doc["bufferViews"][spec["bufferView"]]
    dims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[spec["type"]]
    typ = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}[spec["componentType"]]
    row = struct.Struct("<" + typ * dims)
    start = view.get("byteOffset", 0) + spec.get("byteOffset", 0)
    stride = view.get("byteStride", row.size)
    data = [row.unpack_from(binary, start + i * stride) for i in range(spec["count"])]
    if spec.get("normalized", False):
        return np.asarray(data, dtype=np.float32) / {"B": 255, "H": 65535}[typ]
    return np.asarray(data, dtype=np.float32 if typ == "f" else np.uint32)


class GlbExchangeConformance(unittest.TestCase):
    def _expect(self, fields):
        np.testing.assert_array_equal(fields["positions"], [[2, -1, 4], [3, -1, 4], [2, 0, 4]])
        np.testing.assert_array_equal(fields["indices"], [[0, 1, 2]])
        np.testing.assert_allclose(fields["normals"], [[0, 0, 1]] * 3, rtol=0, atol=1e-7)
        np.testing.assert_allclose(fields["uv"], [[0, 0], [1, 0], [0, 32768 / 65535]],
                                   rtol=0, atol=1e-7)
        np.testing.assert_allclose(fields["colors"], [[1, 0, 0, 1], [0, 128 / 255, 0, 1],
                                                      [0, 0, 1, 128 / 255]], rtol=0, atol=1e-7)

    def _exported(self, data):
        self.assertEqual(struct.unpack_from("<4sII", data), (b"glTF", 2, len(data)))
        size, typ = struct.unpack_from("<I4s", data, 12)
        self.assertEqual(typ, b"JSON")
        self.assertEqual(size % 4, 0)
        doc = json.loads(data[20:20 + size])
        length, typ = struct.unpack_from("<I4s", data, 20 + size)
        self.assertEqual(typ, b"BIN\x00")
        self.assertEqual(length % 4, 0)
        binary = data[28 + size:]
        self.assertEqual(len(binary), length)
        self.assertIn(length - doc["buffers"][0]["byteLength"], range(4))
        scene = doc["scenes"][doc.get("scene", 0)]
        self.assertEqual(len(scene["nodes"]), 1)
        node = doc["nodes"][scene["nodes"][0]]
        # Positions were already baked into world coordinates on import.
        self.assertEqual(node.get("translation", [0, 0, 0]), [0, 0, 0])
        self.assertEqual(node.get("scale", [1, 1, 1]), [1, 1, 1])
        self.assertEqual(node.get("rotation", [0, 0, 0, 1]), [0, 0, 0, 1])
        self.assertEqual(node.get("matrix", np.eye(4).ravel().tolist()), np.eye(4).ravel().tolist())
        primitives = doc["meshes"][node["mesh"]]["primitives"]
        self.assertEqual(len(primitives), 1)
        prim = primitives[0]
        self.assertEqual(prim.get("mode", 4), 4)
        attrs = {"positions": "POSITION", "normals": "NORMAL", "uv": "TEXCOORD_0",
                 "colors": "COLOR_0"}
        pos = doc["accessors"][prim["attributes"]["POSITION"]]
        self.assertEqual(pos["min"], [2, -1, 4])
        self.assertEqual(pos["max"], [3, 0, 4])
        result = {key: _accessor(doc, binary, prim["attributes"][name])
                  for key, name in attrs.items()}
        result["indices"] = _accessor(doc, binary, prim["indices"]).reshape(-1, 3)
        return result

    def test_exchange_to_ml(self):
        from meshtensor import codec, glb, ml
        with tempfile.TemporaryDirectory() as tmp:
            source, mten = Path(tmp) / "source.glb", Path(tmp) / "mesh.mten"
            source.write_bytes(interleaved_glb())
            arrays, metadata = glb.read_glb(source)
            codec.write(mten, arrays, metadata, compression="zlib")
            mesh = ml.load_mesh(mten, attributes=("uv", "normals", "colors"), mmap=False)
            self._expect(mesh)
            summary = ml.inspect_summary(mten)
            self.assertEqual(summary["bounds"], [[2, -1, 4], [3, 0, 4]])
            self.assertLessEqual(len(json.dumps(summary, ensure_ascii=False,
                                                separators=(",", ":")).encode("utf-8")), 4096)
            normalized, transform = ml.normalize_positions(mesh["positions"])
            np.testing.assert_allclose(transform.restore(normalized), mesh["positions"],
                                       rtol=0, atol=1e-6)
            pts, ids, weights = ml.sample_surface(mesh, 128, seed=7, return_info=True)
            np.testing.assert_array_equal(ids, np.zeros(128, dtype=np.int64))
            np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-14)
            self.assertTrue(np.all(weights >= 0))
            expected = np.column_stack((2 + weights[:, 1], -1 + weights[:, 2], np.full(128, 4)))
            np.testing.assert_allclose(pts, expected, rtol=0, atol=2e-7)
            batch = ml.pack_batch([mesh, mesh], attributes=("uv", "colors"))
            np.testing.assert_array_equal(batch["indices"], [[0, 1, 2], [3, 4, 5]])
            np.testing.assert_array_equal(batch["colors"][3:], mesh["colors"])
            np.testing.assert_array_equal(batch["uv"][3:], mesh["uv"])

    def test_exchange_mixed_accessors(self):
        from meshtensor import codec, glb
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.glb"
            source.write_bytes(interleaved_glb())
            fields, metadata = glb.read_glb(source)
            self._expect(fields)
            for mode in ("none", "zlib"):
                with self.subTest(compression=mode):
                    mesh = Path(tmp) / (mode + ".mten")
                    out = Path(tmp) / (mode + ".glb")
                    codec.write(mesh, fields, metadata, compression=mode)
                    decoded, meta = codec.read(mesh, mmap=False)
                    self._expect(decoded)
                    glb.write_glb(out, decoded, meta)
                    self._expect(self._exported(out.read_bytes()))


if __name__ == "__main__":
    unittest.main()
