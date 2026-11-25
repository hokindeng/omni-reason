from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from src.pipeline.event_stream import EventStream


class EventStreamTests(unittest.TestCase):
    def test_exact_publisher_start_inclusive_end_exclusive_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.hdf5"
            times = np.asarray([500, 2_100, 4_999, 5_000, 7_100, 9_000], dtype=np.int64)
            with h5py.File(path, "w") as handle:
                events = handle.create_group("events")
                events.create_dataset("t", data=times)
                events.create_dataset("x", data=np.arange(len(times), dtype=np.uint16))
                events.create_dataset("y", data=np.zeros(len(times), dtype=np.uint16))
                events.create_dataset("p", data=np.asarray([0, 1, 0, 1, 0, 1], dtype=np.uint8))
                handle.create_dataset(
                    "ms_to_idx",
                    data=np.searchsorted(times, np.arange(11, dtype=np.int64) * 1_000, side="left"),
                )
                handle.create_dataset("t_offset", data=np.asarray(1_000_000, dtype=np.int64))
            with EventStream(path) as stream:
                self.assertEqual(stream.start_us, 1_000_000)
                result = stream.slice(1_002_000, 1_005_000)
                self.assertEqual(result["t"].tolist(), [1_002_100, 1_004_999])
                self.assertEqual(result["x"].tolist(), [1, 2])
                self.assertEqual(stream.count(1_002_000, 1_005_000), 2)


if __name__ == "__main__":
    unittest.main()
