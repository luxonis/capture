import json
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import depthai as dai
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capture_data import capture, save_frame


class FrameQueue:
    def __init__(self, names):
        self.names = names
        self.reads = 0

    def tryGet(self):
        self.reads += 1
        if self.names == ("rgb",) and self.reads % 2:
            return None
        timestamp = self.reads * 100
        if len(self.names) == 1:
            return self.frame(timestamp)
        return {name: self.frame(timestamp + offset) for offset, name in enumerate(self.names)}

    @staticmethod
    def frame(timestamp):
        frame = dai.ImgFrame()
        frame.setCvFrame(np.full((4, 4), 42, dtype=np.uint8), dai.ImgFrame.Type.GRAY8)
        frame.setTimestamp(dai.Clock.now())
        frame.setTimestampDevice(timedelta(milliseconds=timestamp))
        return frame


class UnifiedCaptureTest(unittest.TestCase):
    def record(self, queues, **options):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            pipeline = SimpleNamespace(isRunning=lambda: True)
            args = SimpleNamespace(**({"warmup": 0, "preview": False, "num_frames": 3,
                                       "timeout": 1, "format": "npy"} | options))
            counts = {name: 0 for names in queues for name in names}
            descriptions = {
                name: dict(kind="image", device_timestamps_us=[], lens_positions=[], sequence_numbers=[])
                for name in counts
            }
            for name in counts:
                (folder / name).mkdir()
            capture(pipeline, queues, descriptions, folder, args, counts)
            files = {path.stem: np.load(path, allow_pickle=False) for path in folder.glob("*/*.npy")}
            return counts, descriptions, files

    def test_exact_counts_and_shared_stereo_keys(self):
        queues = {names: FrameQueue(names) for names in (("left", "right"), ("rgb",))}
        counts, descriptions, files = self.record(queues)
        self.assertEqual(counts, {"left": 3, "right": 3, "rgb": 3})
        self.assertEqual(queues[("left", "right")].reads, 3)
        for name in ("left", "right"):
            self.assertEqual(sorted(key for key in files if key.startswith(name)),
                             [f"{name}_{ts}" for ts in (100, 200, 300)])
        self.assertEqual(descriptions["right"]["device_timestamps_us"], [101000, 201000, 301000])
        np.testing.assert_array_equal(files["right_100"], np.full((4, 4), 42))

    def test_warmup_uses_each_streams_first_frame_timestamp(self):
        def queue(timestamps):
            frames = []
            for timestamp in timestamps:
                frame = FrameQueue.frame(timestamp)
                frame.setTimestamp(timedelta(milliseconds=timestamp))
                frames.append(frame)
            return SimpleNamespace(tryGet=iter(frames).__next__)

        queues = {("left",): queue([1000, 1500, 2000]), ("rgb",): queue([5000, 5750, 6000])}
        _, _, files = self.record(queues, warmup=1, num_frames=1)
        self.assertEqual(set(files), {"left_2000", "rgb_6000"})

    def test_missing_stream_times_out(self):
        queues = {("tof_depth",): SimpleNamespace(tryGet=lambda: None)}
        with patch("capture_data.time.monotonic", side_effect=[10, 11]):
            with self.assertRaisesRegex(RuntimeError, r"Timed out waiting for tof_depth \(0/3\)"):
                self.record(queues)

    def test_raw_npy_preserves_payload(self):
        original = np.array([0, 255, 17, 0, 128], dtype=np.uint8)
        frame = dai.ImgFrame()
        frame.setData(original)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tof_raw_100.npy"
            save_frame(frame, path, "raw", "npy")
            payload = np.load(path, allow_pickle=False)
            self.assertEqual(payload.dtype, np.uint8)
            self.assertEqual(payload.tobytes(), original.tobytes())

    def test_stream_metadata_serializes_to_json(self):
        _, descriptions, _ = self.record({("left",): FrameQueue(("left",))}, num_frames=1)
        metadata = json.loads(json.dumps(descriptions))["left"]
        self.assertEqual(metadata["device_timestamps_us"], [100000])
        self.assertEqual(metadata["sequence_numbers"], [0])
        self.assertEqual(metadata["width"], 4)
        self.assertEqual(len(metadata["intrinsics"]), 3)
        self.assertEqual(len(metadata["transform"]), 3)


if __name__ == "__main__":
    unittest.main()
