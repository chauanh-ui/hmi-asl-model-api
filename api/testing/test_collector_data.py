"""Kiểm thử đọc file của trang thu dữ liệu và gửi qua /predict/attempt.

Chạy: python -m unittest api.testing.test_collector_data -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.collector_data import load_collector_files, predict_all, summarize, to_attempt_request

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "features/testing/fixtures/A_example.json").read_text(encoding="utf-8"))


def collector_file(participant, letters, mirrored=False):
    """Tạo file giống hệt định dạng collector/index.html xuất ra."""
    samples = []
    for i, letter in enumerate(letters):
        lms = [list(map(float, p)) for p in FIXTURE["landmarks"]]
        samples.append({
            "id": f"{participant}-{letter}-{i}",
            "letter": letter,
            "captured_at": "2026-11-28T00:00:00Z",
            "image_width": FIXTURE["image_width"],
            "image_height": FIXTURE["image_height"],
            "duration_ms": 1440,
            "hand_ratio": 1,
            "frames": [{"handedness": "Right", "timestamp_ms": t * 80, "landmarks": lms} for t in range(19)],
        })
    return {"schema": "signora-collector-v1", "tool_version": "1.0", "participant": participant,
            "coordinate_space": "mediapipe_image_normalized_v1", "mirrored": mirrored, "samples": samples}


class CollectorDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data):
        (self.dir / name).write_text(json.dumps(data), encoding="utf-8")

    def test_load_summary_and_dedupe(self):
        self.write("p01.json", collector_file("p01", ["A", "A", "B"]))
        self.write("p01_again.json", collector_file("p01", ["A", "A", "B"]))  # gửi lại cùng file
        self.write("p02.json", collector_file("P02", ["A"]))
        samples = load_collector_files([self.dir])
        self.assertEqual(summarize(samples), {"P01": {"A": 2, "B": 1}, "P02": {"A": 1}})

    def test_mirrored_file_rejected(self):
        self.write("bad.json", collector_file("P01", ["A"], mirrored=True))
        with self.assertRaises(ValueError):
            load_collector_files([self.dir])

    def test_samples_are_valid_attempt_requests(self):
        self.write("p01.json", collector_file("P01", ["A", "B"]))
        samples = load_collector_files([self.dir])
        self.assertEqual(to_attempt_request(samples[0])["target_label"], "A")
        results = predict_all(samples)
        self.assertEqual([r["http_status"] for r in results], [200, 200])
        self.assertEqual([r["predicted"] for r in results], ["A", "A"])
        self.assertEqual([r["correct"] for r in results], [True, False])


if __name__ == "__main__":
    unittest.main()
