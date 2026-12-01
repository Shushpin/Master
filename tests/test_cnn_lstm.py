from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.cnn_lstm.dataset import (  # noqa: E402
    load_split_examples,
    map_gesture_label,
    read_csv,
    rgb_clip_to_tensor,
    validate_input_files,
    validate_manifest_split_metadata,
)
from experiments.cnn_lstm.model import MobileNetV3SmallLSTM  # noqa: E402
from src.ipnhands import sample_frame_indices  # noqa: E402

CONFIG_PATH = ROOT / "experiments/cnn_lstm/config.toml"


def load_config():
    import tomllib
    with CONFIG_PATH.open("rb") as stream:
        return tomllib.load(stream)


class CNNLSTMPipelineTests(unittest.TestCase):
    def test_temporal_sampling_matches_hands_one_based_inclusive_protocol(self):
        self.assertEqual(sample_frame_indices(10, 20, 12), [10, 11, 12, 13, 14, 15, 15, 16, 17, 18, 19, 20])
        self.assertEqual(sample_frame_indices(7, 8, 12)[0], 7)
        self.assertEqual(sample_frame_indices(7, 8, 12)[-1], 8)
        self.assertLess(len(set(sample_frame_indices(7, 8, 12))), 12)

    def test_label_mapping_is_zero_based_and_excludes_nog(self):
        config = load_config()
        self.assertEqual(map_gesture_label(1, config), 0)
        self.assertEqual(map_gesture_label(14, config), 13)
        with self.assertRaisesRegex(ValueError, "NOG"):
            map_gesture_label(0, config)

    @unittest.skipUnless((ROOT / "results/audit/dataset_manifest.csv").is_file() and (ROOT / "results/audit/train_validation_split.csv").is_file() and (ROOT / "data/annotations/classes.txt").is_file(), "local dataset metadata not prepared; see README")
    def test_split_video_counts_and_train_validation_are_disjoint(self):
        config = load_config()
        split_rows = read_csv(ROOT / config["data"]["split_file"])
        counts = {}
        for split in ("train", "validation", "test"):
            counts[split] = sum(row["proposed_train_val_test"] == split for row in split_rows)
        self.assertEqual(counts, {"train": 124, "validation": 24, "test": 52})
        train = load_split_examples(config, "train")
        validation = load_split_examples(config, "validation")
        self.assertEqual((len(train), len(validation)), (3188, 603))
        self.assertFalse({x["video_id"] for x in train} & {x["video_id"] for x in validation})
        self.assertTrue(all(0 <= x["label"] <= 13 for x in train + validation))

    @unittest.skipUnless((ROOT / "results/audit/dataset_manifest.csv").is_file() and (ROOT / "results/audit/train_validation_split.csv").is_file() and (ROOT / "data/annotations/classes.txt").is_file(), "local dataset metadata not prepared; see README")
    def test_test_preflight_checks_only_video_and_annotation_file_metadata(self):
        config = load_config()
        checked = validate_input_files(config, "test")
        self.assertEqual(checked["videos"], 52)
        self.assertEqual(checked["annotation_files"], 52)
        self.assertEqual(config["runtime"]["expected_test_segments"], 1380)

    @unittest.skipUnless((ROOT / "results/audit/dataset_manifest.csv").is_file() and (ROOT / "results/audit/train_validation_split.csv").is_file() and (ROOT / "data/annotations/classes.txt").is_file(), "local dataset metadata not prepared; see README")
    def test_official_test_manifest_counts_classes_and_nog_exclusion_without_frames(self):
        config = load_config()
        info = validate_manifest_split_metadata(config, "test")
        self.assertEqual(info["eligible_videos"], 52)
        self.assertEqual(info["eligible_segments"], 1380)
        self.assertEqual(info["gesture_class_ids"], list(range(1, 15)))
        self.assertEqual(info["excluded_nog_segments"], 692)
        self.assertFalse(info["frames_loaded"])

    def test_rgb_tensor_shape_and_imagenet_normalization(self):
        config = load_config()
        clip = np.zeros((12, 112, 112, 3), dtype=np.uint8)
        tensor = rgb_clip_to_tensor(clip, config)
        self.assertEqual(tuple(tensor.shape), (12, 3, 112, 112))
        self.assertEqual(tensor.dtype, torch.float32)
        expected = -torch.tensor(config["preprocessing"]["normalize_mean"]) / torch.tensor(config["preprocessing"]["normalize_std"])
        torch.testing.assert_close(tensor[0, :, 0, 0], expected)

    def test_cnn_lstm_forward_shape(self):
        model = MobileNetV3SmallLSTM(pretrained=False, freeze_backbone=True).eval()
        sample = torch.zeros((1, 12, 3, 112, 112), dtype=torch.float32)
        with torch.inference_mode():
            output = model(sample)
        self.assertEqual(tuple(output.shape), (1, 14))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))


if __name__ == "__main__":
    unittest.main()
