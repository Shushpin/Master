from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn


def count_training_classes(
    train_examples: Sequence[dict[str, Any]],
    class_ids: Sequence[int],
) -> list[int]:
    ids = [int(value) for value in class_ids]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("class_ids must be a non-empty sequence of unique IDs")
    positions = {class_id: index for index, class_id in enumerate(ids)}
    counts = [0] * len(ids)
    for item in train_examples:
        class_id = int(item["class_id"])
        if class_id not in positions:
            raise ValueError(f"training example has unconfigured class ID {class_id}")
        expected_label = positions[class_id]
        if "label" in item and int(item["label"]) != expected_label:
            raise ValueError(
                f"class ID {class_id} maps to label {expected_label}, "
                f"but the training example contains label {item['label']}"
            )
        counts[expected_label] += 1
    if any(count <= 0 for count in counts):
        raise ValueError(f"every configured class needs train examples; counts={counts}")
    return counts


def inverse_sqrt_mean_one_weights(class_counts: Sequence[int]) -> list[float]:
    counts = [int(value) for value in class_counts]
    if not counts or any(value <= 0 for value in counts):
        raise ValueError("class_counts must contain positive counts for every class")
    raw = [1.0 / math.sqrt(value) for value in counts]
    mean_raw = sum(raw) / len(raw)
    return [value / mean_raw for value in raw]


def build_loss_function(
    config: dict[str, Any],
    train_examples: Sequence[dict[str, Any]],
    device: torch.device,
) -> tuple[nn.CrossEntropyLoss, dict[str, Any]]:
    training = config.get("training", {})
    name = training.get("loss", "CrossEntropyLoss")
    class_ids = [int(value) for value in config["data"]["gesture_class_ids"]]
    if class_ids != list(range(1, len(class_ids) + 1)):
        raise ValueError("gesture class IDs must be ordered consecutively from 1")

    if name == "CrossEntropyLoss":
        return nn.CrossEntropyLoss(), {
            "name": name,
            "weighted": False,
            "class_ids": class_ids,
            "class_counts": None,
            "weights": None,
            "class_table": [],
        }
    if name != "WeightedCrossEntropyLoss":
        raise ValueError(f"unsupported training loss: {name}")

    strategy = training.get("class_weight_strategy")
    normalization = training.get("class_weight_normalization")
    if strategy != "inverse_sqrt_train_frequency":
        raise ValueError(f"unsupported class weight strategy: {strategy}")
    if normalization != "mean_1":
        raise ValueError(f"unsupported class weight normalization: {normalization}")

    counts = count_training_classes(train_examples, class_ids)
    weights = inverse_sqrt_mean_one_weights(counts)
    table = [
        {
            "class_id": class_id,
            "cross_entropy_index": index,
            "train_count": counts[index],
            "weight": weights[index],
        }
        for index, class_id in enumerate(class_ids)
    ]
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    return criterion, {
        "name": name,
        "weighted": True,
        "strategy": strategy,
        "normalization": normalization,
        "class_ids": class_ids,
        "class_counts": counts,
        "weights": weights,
        "class_table": table,
    }
