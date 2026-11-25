import copy
import gzip
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from tfrecord import example_pb2

from src.pipeline.config import audit_population, read_json, write_json
from src.pipeline.source import masked_crc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stream_intake import HashReader, stream_records


class ExpandedIntakeTests(unittest.TestCase):
    def wire(self, step):
        ex = example_pb2.Example()
        ex.features.feature["step_id"].int64_list.value.append(step)
        data = ex.SerializeToString()
        size = struct.pack("<Q", len(data))
        return (
            size
            + struct.pack("<I", masked_crc(size))
            + data
            + struct.pack("<I", masked_crc(data))
        )

    def test_stream_preserves_wire_across_gzip_members_and_rejects_crc(self):
        wires = [self.wire(0), self.wire(1)]
        packed = b"".join(gzip.compress(w, mtime=0) for w in wires)
        reader = HashReader(io.BytesIO(packed))
        records = list(stream_records(reader, with_frame=True))
        self.assertEqual([wire for _, wire in records], wires)
        self.assertEqual([f["step_id"].int64_list.value[0] for f, _ in records], [0, 1])
        self.assertEqual(reader.size, len(packed))
        broken = wires[0][:-1] + bytes([wires[0][-1] ^ 1])
        with self.assertRaises(ValueError):
            list(stream_records(HashReader(io.BytesIO(gzip.compress(broken)))))

    def test_compressed_manifest_is_reproducible_and_exclusive(self):
        data = {"instruction": "搜索 hotels", "rows": [1, 2, 3]}
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("a.json.gz", "b.json.gz")]
            for path in paths:
                write_json(path, data)
                self.assertEqual(read_json(path), data)
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
            before = paths[0].read_bytes()
            with self.assertRaises(FileExistsError):
                write_json(paths[0], {"different": True})
            self.assertEqual(paths[0].read_bytes(), before)

    def test_population_rejects_future_history_and_split_leak(self):
        row = {
            "action_type": 4,
            "mode": "tap",
            "yx_touch": [0.5, 0.5],
            "yx_lift": [0.5, 0.5],
            "history_records": [
                {"step_id": 0, "source_shard": "s", "image_sha256": "h"}
            ],
            "step_id": 0,
            "source_shard": "s",
            "image_sha256": "h",
            "instruction": "find hotels",
            "sample_id": "1",
            "logical_id": "one",
            "episode_id": "episode",
            "instruction_template": "find hotels",
            "split_group": "search",
            "split": "train",
        }
        audit_population([row])
        bad = copy.deepcopy(row)
        bad["history_records"].append(dict(bad["history_records"][0], step_id=1))
        with self.assertRaisesRegex(ValueError, "history"):
            audit_population([bad])
        other = dict(
            row, sample_id="2", logical_id="two", episode_id="other", split="test"
        )
        with self.assertRaisesRegex(ValueError, "split leakage"):
            audit_population([row, other])
