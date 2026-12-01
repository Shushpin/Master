from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ipnhands import (  # noqa: E402
    Segment,
    build_manifest_row,
    frame_landmarks,
    iter_video_frames,
    parse_annotation_lines,
    read_frame_at,
    read_handsh_frame_at,
    sample_frame_indices,
    validate_segments,
    validate_splits,
    video_id_from_name,
)


class AnnotationTests(unittest.TestCase):
    def test_parses_one_based_inclusive_rows(self):
        result = parse_annotation_lines(["0, 1, 40", "14, 41, 45"], class_ids=range(15))
        self.assertEqual(result, [Segment(0, 1, 40), Segment(14, 41, 45)])
        self.assertEqual(result[0].frame_count, 40)
        self.assertEqual(result[1].frame_count, 5)

    def test_rejects_unknown_classes_and_bad_intervals(self):
        with self.assertRaises(ValueError):
            parse_annotation_lines(["15, 1, 2"])
        with self.assertRaises(ValueError):
            parse_annotation_lines(["1, 0, 2"])
        with self.assertRaises(ValueError):
            parse_annotation_lines(["1, 4, 3"])

    def test_detects_gaps_overlap_and_out_of_bounds(self):
        contiguous = [Segment(0, 1, 2), Segment(1, 3, 5)]
        self.assertEqual(validate_segments(contiguous, 5), [])
        issues = validate_segments([Segment(0, 1, 3), Segment(1, 3, 7)], 6)
        self.assertTrue(any(issue.startswith("overlap") for issue in issues))
        self.assertIn("end_out_of_bounds:1", issues)


class IndexAndLandmarkTests(unittest.TestCase):
    def test_filename_mapping_preserves_dataset_identifier(self):
        self.assertEqual(video_id_from_name("1CM1_1_R_#217.avi"), "1CM1_1_R_#217")

    def test_even_frame_sampling_is_one_based_and_inclusive(self):
        self.assertEqual(sample_frame_indices(1, 5, 3), [1, 3, 5])
        self.assertEqual(sample_frame_indices(4, 4, 4), [4, 4, 4, 4])
        with self.assertRaises(ValueError):
            sample_frame_indices(0, 2, 2)

    def test_empty_and_detected_hand_landmarks(self):
        points = {str(i): [0.1, 0.2, 0.0] for i in range(21)}
        data = {
            "sample_000001.jpg": {"hand_landmarks": []},
            "sample_000002.jpg": {"hand_landmarks": [{"handedness": "Right", "landmarks": points}]},
        }
        self.assertEqual(frame_landmarks(data, "sample", 1), [])
        self.assertEqual(len(frame_landmarks(data, "sample", 2)), 1)
        with self.assertRaises(KeyError):
            frame_landmarks(data, "sample", 3)

    def test_video_frame_reader_uses_one_based_index(self):
        path = ROOT / "data/raw/videos/videos/1CM1_1_R_#217.avi"
        if not path.exists():
            self.skipTest("local IPN HandS video is not present")
        first = read_frame_at(path, 1)
        third = read_frame_at(path, 3)
        self.assertEqual(first.shape, (480, 640, 3))
        self.assertEqual(third.shape, (480, 640, 3))
        frames = list(iter_video_frames(path, 1, 3))
        self.assertEqual([i for i, _ in frames], [1, 2, 3])

    def test_handsh_reader_applies_fps30_timeline(self):
        path = ROOT / "data/raw/videos/videos/1CM1_3_R_#225.avi"
        if not path.exists():
            self.skipTest("local IPN HandS video is not present")
        frame = read_handsh_frame_at(path, 1)
        self.assertEqual(frame.shape, (480, 640, 3))


class SplitAndManifestTests(unittest.TestCase):
    def test_train_test_isolation_and_coverage(self):
        self.assertEqual(validate_splits(["a", "b"], ["c"], ["a", "b", "c"]), [])
        self.assertIn("train_test_overlap", validate_splits(["a"], ["a"], ["a"]))
        self.assertIn("split_coverage_mismatch", validate_splits(["a"], [], ["a", "b"]))

    def test_manifest_uses_same_interval_and_flags_unavailable_tail(self):
        row = build_manifest_row(
            video_id="sample", video_path="videos/sample.avi", annotation_path="ann/sample.txt",
            landmarks_path="lm/sample.json", split="train", class_id=1, class_code="P1F",
            class_name="Pointing", segment_index=0, start_frame=1, end_frame=30,
            frames_ipnhands_expected=40, video_frames_decoded=29, landmarks_frame_count=40,
        )
        self.assertEqual(row["frame_count"], 30)
        self.assertEqual(row["duration_seconds_at_30fps"], 1.0)
        self.assertIn("extends_past_fully_decoded_video", row["segment_validation_status"])


if __name__ == "__main__":
    unittest.main()
