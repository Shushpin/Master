from __future__ import annotations

import csv
import json
import logging
import math
import platform
import random
import tomllib
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.toml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def resolve_path(value: str) -> Path:
    return (PROJECT_ROOT / value).resolve()


def configure_logging(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("landmarks_svm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_path is not None:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_examples(config: dict[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    data = config["data"]
    manifest = read_csv(resolve_path(data["manifest"]))
    split_rows = read_csv(resolve_path(data["split_file"]))
    assignment = {row["video_id"]: row for row in split_rows}
    if len(assignment) != len(split_rows):
        raise ValueError("Split file contains duplicate video_id values")
    classes = set(map(int, data["gesture_class_ids"]))
    examples: list[dict[str, Any]] = []
    for row in manifest:
        video_id = row["video_id"]
        if video_id not in assignment:
            raise ValueError(f"Video missing from split registry: {video_id}")
        fold = assignment[video_id]["proposed_train_val_test"]
        if fold != split:
            continue
        official = assignment[video_id]["official_split"]
        if split in {"train", "validation"} and official != "train":
            raise ValueError(f"Leakage guard: {video_id} is not from official train")
        if split == "test" and official != "test":
            raise ValueError(f"Leakage guard: {video_id} is not from official test")
        class_id = int(row["class_id"])
        if class_id not in classes or row["segment_validation_status"] != "ok":
            continue
        examples.append({
            **row,
            "class_id": class_id,
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "segment_index": int(row["segment_index"]),
            "fold": fold,
            "official_split": official,
        })
    examples.sort(key=lambda x: (x["video_id"], x["segment_index"]))
    if not examples:
        raise ValueError(f"No valid examples found for split={split}")
    return examples


def select_smoke_examples(
    examples: list[dict[str, Any]], per_class: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        by_class[example["class_id"]].append(example)
    selected: list[dict[str, Any]] = []
    for class_id in sorted(by_class):
        candidates = list(by_class[class_id])
        rng.shuffle(candidates)
        selected.extend(candidates[:per_class])
    expected = set(x["class_id"] for x in examples)
    actual = set(x["class_id"] for x in selected)
    if actual != expected:
        raise ValueError(f"Smoke sample misses classes: {sorted(expected - actual)}")
    return sorted(selected, key=lambda x: (x["video_id"], x["segment_index"]))


def _ordered_hand_slots(hands: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Assign detected hands to stable Left/Right slots, with fallback slots."""
    slots: list[dict[str, Any] | None] = [None, None]
    leftovers: list[dict[str, Any]] = []
    for hand in hands:
        side = str(hand.get("handedness", "")).lower()
        index = 0 if side == "left" else 1 if side == "right" else None
        if index is not None and slots[index] is None:
            slots[index] = hand
        else:
            leftovers.append(hand)
    for index in range(2):
        if slots[index] is None and leftovers:
            slots[index] = leftovers.pop(0)
    return slots


def segment_features(
    landmark_data: dict[str, Any],
    video_id: str,
    start_frame: int,
    end_frame: int,
    feature_config: dict[str, Any],
) -> np.ndarray:
    """Create a fixed-length shape + motion descriptor for one segment.

    Per-frame hand shape is wrist-centered and optionally scaled by palm width.
    Wrist displacement preserves global motion; masks distinguish missing
    detections from measured zero-valued coordinates.
    """
    from src.ipnhands import frame_landmarks, sample_frame_indices

    n_samples = int(feature_config["temporal_samples"])
    indices = sample_frame_indices(start_frame, end_frame, n_samples)
    local = np.zeros((n_samples, 2, 63), dtype=np.float32)
    root = np.zeros((n_samples, 2, 3), dtype=np.float32)
    mask = np.zeros((n_samples, 2), dtype=np.float32)
    raw_roots: list[list[np.ndarray | None]] = [[None, None] for _ in indices]
    palm_scales: list[list[float | None]] = [[None, None] for _ in indices]

    for t, frame_index in enumerate(indices):
        hands = _ordered_hand_slots(frame_landmarks(landmark_data, video_id, frame_index))
        for slot, hand in enumerate(hands):
            if hand is None:
                continue
            point_map = hand.get("landmarks")
            if not isinstance(point_map, dict) or any(str(i) not in point_map for i in range(21)):
                raise ValueError(f"Invalid 21-point hand entry: {video_id} frame {frame_index}")
            coords = np.asarray([point_map[str(i)] for i in range(21)], dtype=np.float32)
            if coords.shape != (21, 3) or not np.isfinite(coords).all():
                raise ValueError(f"Invalid coordinates: {video_id} frame {frame_index}")
            wrist = coords[0]
            palm_width = float(np.linalg.norm(coords[5, :2] - coords[17, :2]))
            if palm_width < 1e-6:
                palm_width = 1.0
            scale = palm_width if feature_config["normalize_by_palm_width"] else 1.0
            local[t, slot] = ((coords - wrist) / scale).reshape(-1)
            raw_roots[t][slot] = wrist.copy()
            palm_scales[t][slot] = scale
            mask[t, slot] = 1.0

    # Wrist trajectory is measured relative to the first detected position.
    for slot in range(2):
        detected = [i for i in range(n_samples) if raw_roots[i][slot] is not None]
        if detected and feature_config["include_wrist_trajectory"]:
            first = raw_roots[detected[0]][slot]
            for i in detected:
                root[i, slot] = (raw_roots[i][slot] - first) / float(palm_scales[i][slot])

    # Sequence: two hands x (63 local coordinates + 3 trajectory + 1 mask).
    frame_parts = [local]
    if feature_config["include_wrist_trajectory"]:
        frame_parts.append(root)
    if feature_config["include_detection_mask"]:
        frame_parts.append(mask[:, :, None])
    sequence = np.concatenate(frame_parts, axis=2).reshape(-1)
    summaries: list[np.ndarray] = []
    if feature_config["include_temporal_statistics"]:
        for slot in range(2):
            observed = mask[:, slot] > 0
            if observed.any():
                summaries.extend([
                    local[observed, slot].mean(axis=0),
                    local[observed, slot].std(axis=0),
                ])
            else:
                summaries.extend([np.zeros(63, dtype=np.float32)] * 2)
            detected = [i for i in range(n_samples) if raw_roots[i][slot] is not None]
            if detected:
                track = root[detected, slot]
                summaries.append(track[-1] - track[0])
                if len(detected) > 1:
                    dt = np.diff(np.asarray([indices[i] for i in detected], dtype=np.float32)) / 30.0
                    velocity = np.diff(track, axis=0) / np.maximum(dt[:, None], 1e-6)
                    summaries.extend([velocity.mean(axis=0), velocity.std(axis=0)])
                else:
                    summaries.extend([np.zeros(3, dtype=np.float32)] * 2)
            else:
                summaries.extend([np.zeros(3, dtype=np.float32)] * 3)
            summaries.append(np.asarray([observed.mean()], dtype=np.float32))
        summaries.append(np.asarray([(end_frame - start_frame + 1) / 30.0], dtype=np.float32))
    result = np.concatenate([sequence, *summaries]).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite feature vector for {video_id}:{start_frame}-{end_frame}")
    return result


def extract_dataset(
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], float]:
    import json
    from itertools import groupby

    landmarks_dir = resolve_path(config["data"]["landmarks_dir"])
    features: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[dict[str, Any]] = []
    started = time.perf_counter()
    grouped = [(video_id, list(group)) for video_id, group in groupby(examples, key=lambda x: x["video_id"])]
    progress = tqdm(
        total=len(examples), desc="Ознаки", unit="сегм.",
        disable=not config.get("runtime", {}).get("progress", True),
    )
    for video_id, video_examples in grouped:
        path = landmarks_dir / f"{video_id}.json"
        with path.open(encoding="utf-8") as stream:
            landmark_data = json.load(stream)
        for example in video_examples:
            vector = segment_features(
                landmark_data, video_id, example["start_frame"], example["end_frame"],
                config["features"],
            )
            features.append(vector)
            labels.append(example["class_id"])
            metadata.append({
                "video_id": video_id,
                "segment_index": example["segment_index"],
                "class_id": example["class_id"],
                "start_frame": example["start_frame"],
                "end_frame": example["end_frame"],
                "split": example["fold"],
            })
            progress.update(1)
        del landmark_data
    progress.close()
    elapsed = time.perf_counter() - started
    matrix = np.vstack(features)
    logger.info("Ознаки: %d сегментів × %d ознак; extraction %.2f s", *matrix.shape, elapsed)
    return matrix, np.asarray(labels, dtype=np.int64), metadata, elapsed


def create_run_dir(config: dict[str, Any], name: str | None = None, smoke: bool = False) -> Path:
    base = resolve_path(config["runtime"]["output_dir"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = name or ("smoke" if smoke else "run")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    path = base / f"{stamp}_{safe}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_metrics(
    output_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: list[int],
    class_names: dict[int, str],
    timing: dict[str, float],
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    report = classification_report(
        y_true, y_pred, labels=class_ids,
        target_names=[class_names.get(i, str(i)) for i in class_ids],
        output_dict=True, zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "sample_count": int(len(y_true)),
        "class_ids": class_ids,
        "per_class": report,
        "timing": timing,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "confusion_matrix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *[class_names.get(i, str(i)) for i in class_ids]])
        for class_id, values in zip(class_ids, cm):
            writer.writerow([class_names.get(class_id, str(class_id)), *values.tolist()])
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_ids)), [class_names.get(i, str(i)) for i in class_ids], rotation=60, ha="right")
    ax.set_yticks(range(len(class_ids)), [class_names.get(i, str(i)) for i in class_ids])
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    ax.set_title("Confusion matrix")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics


def class_name_map(path: Path) -> dict[int, str]:
    return {int(row["id"]): row["gesture"] for row in read_csv(path)}


def write_predictions(path: Path, metadata: list[dict[str, Any]], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["video_id", "segment_index", "class_id", "start_frame", "end_frame", "split", "predicted_class_id", "correct"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, truth, prediction in zip(metadata, y_true, y_pred):
            writer.writerow({**row, "predicted_class_id": int(prediction), "correct": bool(truth == prediction)})


def model_prediction_timing(model: Any, X: np.ndarray, repeats: int = 3) -> dict[str, float]:
    model.predict(X[:1])  # warm-up
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X)
        values.append(time.perf_counter() - start)
    mean_batch = float(np.mean(values))
    return {
        "prediction_batch_seconds_mean": mean_batch,
        "classifier_seconds_per_segment_mean": mean_batch / max(1, len(X)),
        "classifier_segments_per_second": len(X) / mean_batch if mean_batch else math.inf,
        "timing_scope": "SVM prediction only; excludes JSON I/O and feature extraction",
    }


def environment_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
