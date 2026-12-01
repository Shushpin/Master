from __future__ import annotations

import copy
import tomllib
import unittest
from pathlib import Path

import torch

from experiments.cnn_lstm.losses import (
    build_loss_function,
    count_training_classes,
    inverse_sqrt_mean_one_weights,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "experiments/cnn_lstm/config.toml"
WEIGHTED_CONFIG = ROOT / "experiments/cnn_lstm/config_weighted_ce.toml"


def read_config(path: Path):
    return tomllib.loads(path.read_text())


def synthetic_examples(counts):
    rows = []
    for class_id, count in enumerate(counts, start=1):
        rows.extend({"class_id": class_id, "label": class_id - 1} for _ in range(count))
    return rows


class WeightedCrossEntropyTests(unittest.TestCase):
    def test_inverse_sqrt_weights_have_expected_order_and_mean_one(self):
        counts = [1, 4, 9]
        weights = inverse_sqrt_mean_one_weights(counts)
        raw = [1.0, 0.5, 1.0 / 3.0]
        expected_mean = sum(raw) / len(raw)
        expected = [item / expected_mean for item in raw]
        self.assertEqual(len(weights), 3)
        for actual, wanted in zip(weights, expected):
            self.assertAlmostEqual(actual, wanted, places=12)
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0, places=12)
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])

    def test_class_id_order_matches_cross_entropy_indices_zero_to_thirteen(self):
        counts = list(range(1, 15))
        config = read_config(WEIGHTED_CONFIG)
        examples = synthetic_examples(counts)
        criterion, metadata = build_loss_function(config, examples, torch.device("cpu"))
        self.assertEqual(metadata["class_ids"], list(range(1, 15)))
        self.assertEqual(metadata["class_counts"], counts)
        self.assertEqual([row["cross_entropy_index"] for row in metadata["class_table"]], list(range(14)))
        self.assertEqual([row["class_id"] for row in metadata["class_table"]], list(range(1, 15)))
        torch.testing.assert_close(torch.tensor(metadata["weights"]), criterion.weight.cpu(), rtol=1e-6, atol=1e-7)
        self.assertEqual(tuple(criterion.weight.shape), (14,))

    def test_weighted_loss_accepts_fourteen_class_logits_and_labels(self):
        config = read_config(WEIGHTED_CONFIG)
        criterion, _ = build_loss_function(config, synthetic_examples([2] * 14), torch.device("cpu"))
        logits = torch.randn(4, 14, requires_grad=True)
        labels = torch.tensor([0, 3, 7, 13], dtype=torch.long)
        loss = criterion(logits, labels)
        self.assertEqual(loss.ndim, 0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_legacy_config_remains_unweighted(self):
        config = read_config(BASE_CONFIG)
        self.assertEqual(config["training"]["loss"], "CrossEntropyLoss")
        criterion, metadata = build_loss_function(config, synthetic_examples([1] * 14), torch.device("cpu"))
        self.assertIsNone(criterion.weight)
        self.assertFalse(metadata["weighted"])
        self.assertIsNone(metadata["weights"])

    def test_class_counts_are_train_only_and_validate_label_mapping(self):
        examples = synthetic_examples([2] * 14)
        counts = count_training_classes(examples, list(range(1, 15)))
        self.assertEqual(counts, [2] * 14)
        invalid = [{"class_id": 14, "label": 0}]
        with self.assertRaisesRegex(ValueError, "maps to label"):
            count_training_classes(invalid, list(range(1, 15)))

    def test_zero_count_classes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive counts"):
            inverse_sqrt_mean_one_weights([2, 0, 3])
        with self.assertRaisesRegex(ValueError, "every configured class"):
            count_training_classes(synthetic_examples([1] * 13), list(range(1, 15)))


if __name__ == "__main__":
    unittest.main()
