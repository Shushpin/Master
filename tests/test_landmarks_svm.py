from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.landmarks_svm.experiment import segment_features  # noqa: E402


def synthetic_hand(dx: float = 0.0) -> dict:
    points = {}
    for i in range(21):
        # Deterministic, non-degenerate points; MCP 5 and 17 define palm width.
        x = 0.40 + (i % 5) * 0.025 + dx
        y = 0.75 - (i // 5) * 0.04
        z = -0.002 * i
        points[str(i)] = [x, y, z]
    points["5"] = [0.35 + dx, 0.60, -0.01]
    points["17"] = [0.50 + dx, 0.60, -0.02]
    return {"handedness": "Right", "landmarks": points}


class LandmarkFeatureTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "temporal_samples": 4,
            "normalize_by_palm_width": True,
            "include_wrist_trajectory": True,
            "include_detection_mask": True,
            "include_temporal_statistics": True,
        }

    def test_fixed_length_finite_temporal_descriptor(self):
        data = {
            f"clip_{i:06d}.jpg": {"hand_landmarks": [synthetic_hand(dx=0.01 * i)]}
            for i in range(1, 11)
        }
        vector = segment_features(data, "clip", 1, 10, self.config)
        self.assertEqual(vector.shape, (4 * 134 + 273,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertGreater(float(np.linalg.norm(vector)), 0.0)

    def test_missing_detections_are_valid_and_finite(self):
        data = {f"empty_{i:06d}.jpg": {"hand_landmarks": []} for i in range(1, 6)}
        vector = segment_features(data, "empty", 1, 5, self.config)
        self.assertEqual(vector.shape, (4 * 134 + 273,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertEqual(float(vector[-2]), 0.0)  # right-hand occupancy ratio


if __name__ == "__main__":
    unittest.main()
