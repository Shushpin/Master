from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import platform
import random
import resource
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from tqdm.auto import tqdm

from experiments.optical_flow_hof_svm.features import (
    feature_fingerprint,
    feature_parameters,
    hof_feature_length,
    temporal_hof_descriptor,
    validate_feature_config,
)
from experiments.optical_flow_hof_svm.video_stream import (
    VideoDecodeError,
    iter_handsh_frames,
)
from src.ipnhands import sample_frame_indices

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
CACHE_FORMAT_VERSION = 1


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    import tomllib

    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    validate_feature_config(config)
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def configure_logging(log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("optical_flow_hof_svm")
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


def split_assignment(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    rows = read_csv(resolve_path(config["data"]["split_file"]))
    assignment = {row["video_id"]: row for row in rows}
    if len(assignment) != len(rows):
        raise ValueError("split file has duplicate video_id values")
    return assignment


def load_examples(config: dict[str, Any], split: str) -> list[dict[str, Any]]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split: {split}")
    assignments = split_assignment(config)
    class_ids = set(map(int, config["data"]["gesture_class_ids"]))
    examples = []
    for row in read_csv(resolve_path(config["data"]["manifest"])):
        video_id = row["video_id"]
        if video_id not in assignments:
            raise ValueError(f"manifest video missing in split file: {video_id}")
        assignment = assignments[video_id]
        if assignment["proposed_train_val_test"] != split:
            continue
        official = assignment["official_split"]
        if split in {"train", "validation"} and official != "train":
            raise RuntimeError(f"leakage guard: {video_id} is not in official train")
        if split == "test" and official != "test":
            raise RuntimeError(f"test evaluation contains non-test video {video_id}")
        class_id = int(row["class_id"])
        # Filter per segment; do not discard an entire recording due to its
        # separate final NOG annotation problem.
        if class_id not in class_ids or row["segment_validation_status"] != "ok":
            continue
        examples.append({
            **row,
            "video_id": video_id,
            "class_id": class_id,
            "segment_index": int(row["segment_index"]),
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "frames_ipnhands_expected": int(row["frames_ipnhands_expected"]),
            "video_path_absolute": resolve_path(row["video_path"]),
            "fold": split,
            "official_split": official,
            "group_prefix_proxy": assignment["group_prefix_proxy"],
        })
    examples.sort(key=lambda x: (x["video_id"], x["segment_index"]))
    if not examples:
        raise ValueError(f"no valid examples in {split}")
    return examples


def assert_no_split_leakage(config: dict[str, Any]) -> None:
    assignments = split_assignment(config)
    folds: dict[str, set[str]] = defaultdict(set)
    for row in assignments.values():
        folds[row["proposed_train_val_test"]].add(row["video_id"])
    if folds["train"] & folds["validation"] or folds["train"] & folds["test"] or folds["validation"] & folds["test"]:
        raise RuntimeError("video ID overlap between train/validation/test")
    group_sets = {
        fold: {row["group_prefix_proxy"] for row in assignments.values() if row["proposed_train_val_test"] == fold}
        for fold in ("train", "validation", "test")
    }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if group_sets[left] & group_sets[right]:
            raise RuntimeError(f"filename-prefix proxy overlap: {left} vs {right}")


def validate_verified_fold_counts(config: dict[str, Any], split: str, examples: list[dict[str, Any]]) -> None:
    validate_runtime_fold_config(config, split)
    assignments = split_assignment(config)
    runtime = config["runtime"]
    expected_videos = int(runtime[f"expected_{split}_videos"])
    actual_videos = sum(1 for row in assignments.values() if row["proposed_train_val_test"] == split)
    expected_segments = int(runtime[f"expected_{split}_segments"])
    if actual_videos != expected_videos or len(examples) != expected_segments:
        raise RuntimeError(
            f"{split} data count changed: videos {actual_videos}/{expected_videos}, "
            f"segments {len(examples)}/{expected_segments}"
        )


def validate_runtime_fold_config(config: dict[str, Any], split: str) -> None:
    """Validate expected fold counts before any official-test lock is created."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split for runtime validation: {split}")
    runtime = config.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("config is missing the [runtime] table")
    keys = (f"expected_{split}_videos", f"expected_{split}_segments")
    missing = [key for key in keys if key not in runtime]
    if missing:
        raise ValueError(f"[runtime] is missing required {split} fold key(s): {', '.join(missing)}")
    for key in keys:
        try:
            value = int(runtime[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"[runtime].{key} must be a positive integer") from exc
        if value <= 0 or str(runtime[key]).strip() != str(value):
            raise ValueError(f"[runtime].{key} must be a positive integer")


def validate_evaluation_preflight(
    config: dict[str, Any], artifact: dict[str, Any], model_path: Path, split: str
) -> dict[str, Any]:
    """Check files, runtime metadata, saved features and estimator shape without reading examples."""
    validate_runtime_fold_config(config, split)
    required_files = {
        "manifest": config["data"]["manifest"],
        "split_file": config["data"]["split_file"],
        "classes_file": config["data"]["classes_file"],
    }
    missing_files = [name for name, value in required_files.items() if not resolve_path(value).is_file()]
    if missing_files:
        raise FileNotFoundError(f"preflight missing required file(s): {', '.join(missing_files)}")
    video_root = resolve_path(config["data"]["video_root"])
    if not video_root.is_dir() or not os.access(video_root, os.R_OK | os.X_OK):
        raise FileNotFoundError(f"preflight video directory is unavailable: {video_root}")
    checked_video_files = 0
    if split == "test":
        assignments = split_assignment(config)
        test_video_ids = {
            video_id for video_id, row in assignments.items()
            if row.get("proposed_train_val_test") == "test"
        }
        expected_videos = int(config["runtime"]["expected_test_videos"])
        if len(test_video_ids) != expected_videos:
            raise ValueError(
                f"test split video count mismatch in split file: {len(test_video_ids)}/{expected_videos}"
            )
        # Inspect only video IDs and paths. No test class labels, predictions,
        # annotations, or feature values are used by preflight.
        video_paths: dict[str, Path] = {}
        for row in read_csv(resolve_path(config["data"]["manifest"])):
            video_id = row.get("video_id")
            if video_id not in test_video_ids:
                continue
            path = resolve_path(row["video_path"])
            previous = video_paths.setdefault(video_id, path)
            if previous != path:
                raise ValueError(f"manifest has inconsistent paths for test video {video_id}")
        missing_ids = sorted(test_video_ids - set(video_paths))
        missing_paths = sorted(video_id for video_id, path in video_paths.items() if not path.is_file())
        if missing_ids or missing_paths:
            raise FileNotFoundError(
                "preflight test video files unavailable; "
                f"missing manifest IDs={missing_ids[:5]}, missing files={missing_paths[:5]}"
            )
        checked_video_files = len(video_paths)
    if not model_path.is_file() or not os.access(model_path, os.R_OK):
        raise FileNotFoundError(f"preflight model file is unavailable: {model_path}")

    output_dir = resolve_path(config["runtime"]["output_dir"])
    output_probe = output_dir if output_dir.exists() else output_dir.parent
    if not output_probe.is_dir() or not os.access(output_probe, os.W_OK | os.X_OK):
        raise PermissionError(f"preflight output location is not writable: {output_probe}")
    cache_dir = resolve_path(config["cache"]["directory"])
    cache_probe = cache_dir if cache_dir.exists() else cache_dir.parent
    if not cache_probe.is_dir() or not os.access(cache_probe, os.W_OK | os.X_OK):
        raise PermissionError(f"preflight feature-cache location is not writable: {cache_probe}")

    pipeline = artifact.get("pipeline")
    if pipeline is None or not callable(getattr(pipeline, "predict", None)):
        raise ValueError("model artifact has no usable prediction pipeline")
    class_ids = artifact.get("class_ids")
    if not isinstance(class_ids, (list, tuple)) or not class_ids:
        raise ValueError("model artifact has no class_ids")
    class_ids = [int(value) for value in class_ids]
    if len(set(class_ids)) != len(class_ids):
        raise ValueError("model artifact class_ids contain duplicates")
    if not isinstance(artifact.get("training_video_ids"), (list, tuple)):
        raise ValueError("model artifact has no training_video_ids list")

    expected_features = hof_feature_length(config)
    actual_features = getattr(pipeline, "n_features_in_", None)
    if actual_features is None:
        named_steps = getattr(pipeline, "named_steps", {})
        actual_features = next(
            (getattr(step, "n_features_in_", None) for step in named_steps.values()
             if getattr(step, "n_features_in_", None) is not None),
            None,
        )
    if actual_features is None or int(actual_features) != expected_features:
        raise ValueError(
            f"model feature dimension mismatch: expected {expected_features}, got {actual_features}"
        )
    named_steps = getattr(pipeline, "named_steps", {})
    classifier = named_steps.get("svm") if hasattr(named_steps, "get") else None
    if classifier is None or not hasattr(classifier, "classes_"):
        raise ValueError("model artifact pipeline is missing the fitted 'svm' classifier")
    if sorted(map(int, classifier.classes_)) != sorted(class_ids):
        raise ValueError("model class_ids do not match fitted classifier classes")

    svm_details = {
        "kernel": getattr(classifier, "kernel", None),
        "C": getattr(classifier, "C", None),
        "gamma": getattr(classifier, "gamma", None),
        "class_weight": getattr(classifier, "class_weight", None),
    }
    scaler = named_steps.get("scaler") if hasattr(named_steps, "get") else None
    scaler_present = scaler is not None and hasattr(scaler, "mean_")
    hof = config["hof"]
    if hof.get("motion_energy_enabled", False):
        expected_hof05 = (
            int(config["temporal"]["sample_count"]) == 12
            and int(config["preprocessing"]["width"]) == 160
            and int(config["preprocessing"]["height"]) == 120
            and int(hof["grid_x"]) == 4
            and int(hof["grid_y"]) == 4
            and int(hof["direction_bins"]) == 8
            and hof.get("temporal_mode") == "bins"
            and int(hof.get("temporal_bins", 0)) == 3
            and hof.get("motion_energy_transform") == "log1p"
        )
        if not expected_hof05:
            raise ValueError("saved extraction config does not match the fixed HOF 05 feature protocol")
        if (
            svm_details["kernel"] != "rbf"
            or float(svm_details["C"]) != 10.0
            or svm_details["gamma"] != "scale"
            or svm_details["class_weight"] != "balanced"
            or not scaler_present
        ):
            raise ValueError("saved estimator does not match the fixed HOF 05 SVM configuration")

    return {
        "split": split,
        "expected_videos": int(config["runtime"][f"expected_{split}_videos"]),
        "expected_segments": int(config["runtime"][f"expected_{split}_segments"]),
        "feature_dimension": expected_features,
        "class_count": len(class_ids),
        "feature_fingerprint": artifact.get("feature_fingerprint"),
        "test_video_files_checked": checked_video_files,
        "temporal_mode": hof.get("temporal_mode", "pooled"),
        "temporal_bins": hof.get("temporal_bins"),
        "motion_energy_enabled": bool(hof.get("motion_energy_enabled", False)),
        "svm": svm_details,
        "standard_scaler_present": scaler_present,
    }


def select_smoke_examples(
    examples: list[dict[str, Any]], per_class: int, seed: int, class_ids: list[int]
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in examples:
        by_class[row["class_id"]].append(row)
    selected = []
    for class_id in class_ids:
        candidates = list(by_class.get(class_id, []))
        if len(candidates) < per_class:
            raise ValueError(f"not enough examples for smoke class {class_id}")
        rng.shuffle(candidates)
        selected.extend(candidates[:per_class])
    return sorted(selected, key=lambda x: (x["video_id"], x["segment_index"]))


def cache_signature(video_path: Path, examples: list[dict[str, Any]], expected_frames: int, fingerprint: str) -> str:
    stat = video_path.stat()
    identity = {
        "fingerprint": fingerprint,
        "video_id": examples[0]["video_id"],
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "expected_frames": expected_frames,
        "segments": [
            [x["segment_index"], x["class_id"], x["start_frame"], x["end_frame"]]
            for x in examples
        ],
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_video_cache(path: Path, signature: str, expected_keys: list[str]) -> tuple[np.ndarray, np.ndarray, dict] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            keys = archive["segment_keys"].astype(str).tolist()
            features = archive["features"].astype(np.float32, copy=False)
            labels = archive["labels"].astype(np.int64, copy=False)
        if (
            metadata.get("format_version") != CACHE_FORMAT_VERSION
            or metadata.get("signature") != signature
            or keys != expected_keys
            or features.ndim != 2
            or features.shape[0] != len(expected_keys)
            or labels.shape != (len(expected_keys),)
            or not np.isfinite(features).all()
        ):
            return None
        return features, labels, metadata
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def save_video_cache(
    path: Path,
    signature: str,
    keys: list[str],
    features: np.ndarray,
    labels: np.ndarray,
    diagnostics: dict[str, Any],
    compressed: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format_version": CACHE_FORMAT_VERSION,
        "signature": signature,
        "source_frames_decoded": diagnostics.get("frames_decoded"),
        "source_frame_count_match": diagnostics.get("frame_count_match"),
        "ffmpeg_warning_lines": diagnostics.get("warning_lines", 0),
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        writer = np.savez_compressed if compressed else np.savez
        writer(
            temp_path,
            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            segment_keys=np.asarray(keys, dtype=np.str_),
            features=features.astype(np.float32, copy=False),
            labels=labels.astype(np.int64, copy=False),
        )
        # numpy appends .npz if passed a path without that suffix. NamedTemporaryFile
        # already ends with .npz.tmp, so save through an opened handle instead.
        generated = Path(str(temp_path) + ".npz")
        if generated.exists():
            generated.replace(temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
        generated = Path(str(temp_path) + ".npz")
        if generated.exists():
            generated.unlink()


def load_saved_extraction_config(current_config: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    """Use the extraction settings embedded in the model, never today's TOML."""
    saved = artifact.get("extraction_config")
    if not isinstance(saved, dict):
        raise ValueError("model artifact does not contain its extraction configuration")
    result = dict(current_config)
    for key in ("preprocessing", "temporal", "farneback", "hof", "cache"):
        if key not in saved:
            raise ValueError(f"model extraction configuration is missing {key}")
        result[key] = saved[key]
    validate_feature_config(result)
    if artifact.get("feature_fingerprint") != feature_fingerprint(result):
        raise ValueError("model feature fingerprint does not match its saved extraction configuration")
    return result


def extract_video_block(
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    logger: logging.Logger,
    fingerprint: str,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    if not examples:
        raise ValueError("empty per-video example block")
    video_id = examples[0]["video_id"]
    if any(row["video_id"] != video_id for row in examples):
        raise ValueError("extract_video_block received multiple video IDs")
    video_path: Path = examples[0]["video_path_absolute"]
    expected = examples[0]["frames_ipnhands_expected"]
    expected_keys = [f"{video_id}:{row['segment_index']}" for row in examples]
    signature = cache_signature(video_path, examples, expected, fingerprint)
    cache_root = resolve_path(config["cache"]["directory"]) / fingerprint
    cache_path = cache_root / f"{video_id}.npz"
    cache_started = time.perf_counter()
    cached = load_video_cache(cache_path, signature, expected_keys)
    cache_read_seconds = time.perf_counter() - cache_started
    if cached is not None:
        X, y, cache_meta = cached
        diagnostic = {
            "video_id": video_id,
            "video_path": str(video_path),
            "expected_frames": expected,
            "decoded_frames": cache_meta.get("source_frames_decoded", "cached"),
            "frame_count_match": cache_meta.get("source_frame_count_match", "cached"),
            "ffmpeg_warning_lines": cache_meta.get("ffmpeg_warning_lines", 0),
            "decode_seconds": 0.0,
            "preprocess_seconds": 0.0,
            "flow_hof_seconds": 0.0,
            "cache_read_seconds": cache_read_seconds,
            "cache_status": "hit",
            "error": "",
        }
        rows = [
            {
                "video_id": video_id,
                "segment_index": row["segment_index"],
                "class_id": row["class_id"],
                "start_frame": row["start_frame"],
                "end_frame": row["end_frame"],
                "split": row["fold"],
            }
            for row in examples
        ]
        return X, y, rows, diagnostic

    sample_count = int(config["temporal"]["sample_count"])
    requests: dict[int, list[tuple[int, int]]] = defaultdict(list)
    segment_sample_indices = []
    for row_index, row in enumerate(examples):
        indices = sample_frame_indices(row["start_frame"], row["end_frame"], sample_count)
        segment_sample_indices.append(indices)
        for temporal_index, frame_index in enumerate(indices):
            requests[frame_index].append((row_index, temporal_index))

    preprocessing = config["preprocessing"]
    out_w, out_h = int(preprocessing["width"]), int(preprocessing["height"])
    interpolation_map = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}
    interpolation_name = preprocessing["resize_interpolation"]
    if interpolation_name not in interpolation_map:
        raise ValueError(f"unsupported resize interpolation: {interpolation_name}")
    sampled: list[list[np.ndarray | None]] = [[None] * sample_count for _ in examples]
    diagnostics: dict[str, Any] = {
        "video_id": video_id,
        "video_path": str(video_path),
        "expected_frames": expected,
        "decoded_frames": 0,
        "frame_count_match": False,
        "ffmpeg_warning_lines": 0,
        "decode_seconds": 0.0,
        "preprocess_seconds": 0.0,
        "flow_hof_seconds": 0.0,
        "cache_read_seconds": cache_read_seconds,
        "cache_status": "miss",
        "error": "",
    }
    logger.info("Video %s: one-pass HandS timeline decode; %d requested sample positions", video_id, len(requests))
    iterator = iter_handsh_frames(
        video_path, int(config["runtime"].get("video_width", 640)),
        int(config["runtime"].get("video_height", 480)), logger, diagnostics,
        fps=int(preprocessing["timeline_fps"]),
    )
    try:
        while True:
            decode_started = time.perf_counter()
            try:
                frame_index, frame_bgr = next(iterator)
            except StopIteration:
                diagnostics["decode_seconds"] += time.perf_counter() - decode_started
                break
            diagnostics["decode_seconds"] += time.perf_counter() - decode_started
            if frame_index not in requests:
                continue
            preprocess_started = time.perf_counter()
            if frame_bgr.shape[:2] != (int(config["runtime"].get("video_height", 480)), int(config["runtime"].get("video_width", 640))):
                raise VideoDecodeError(
                    f"{video_id}: unexpected_frame_shape:{frame_bgr.shape}; HandS expects "
                    f"{config['runtime'].get('video_width',640)}x{config['runtime'].get('video_height',480)}"
                )
            if not preprocessing.get("grayscale", True):
                raise ValueError("current HOF implementation requires grayscale=true")
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (out_w, out_h), interpolation=interpolation_map[interpolation_name])
            diagnostics["preprocess_seconds"] += time.perf_counter() - preprocess_started
            for row_index, temporal_index in requests[frame_index]:
                sampled[row_index][temporal_index] = resized
        diagnostics["ffmpeg_warning_lines"] = diagnostics.get("warning_lines", 0)
        diagnostics["frame_count_match"] = diagnostics["frames_decoded"] == expected
        if not diagnostics["frame_count_match"]:
            logger.warning(
                "Video %s: HandS frame count mismatch; expected=%d decoded=%d. "
                "Only requested indices that were actually decoded will be used.",
                video_id, expected, diagnostics["frames_decoded"],
            )
        missing = sorted(frame for frame in requests if frame > diagnostics["frames_decoded"])
        if missing:
            raise VideoDecodeError(
                f"{video_id}: requested_handsh_frames_unavailable:{missing[:20]}"
                + ("..." if len(missing) > 20 else "")
            )
        no_frame = [
            (row_index, sample_index)
            for row_index, frames in enumerate(sampled)
            for sample_index, frame in enumerate(frames)
            if frame is None
        ]
        if no_frame:
            raise VideoDecodeError(f"{video_id}: internal_unfilled_sample_slots:{no_frame[:20]}")
    except Exception as exc:
        diagnostics["error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("Video feature extraction failed for %s", video_id)
        raise
    finally:
        iterator.close()

    X_rows = []
    y_rows = []
    row_metadata = []
    for row, frame_list in zip(examples, sampled):
        descriptor, elapsed = temporal_hof_descriptor(frame_list, config)
        diagnostics["flow_hof_seconds"] += elapsed
        X_rows.append(descriptor)
        y_rows.append(row["class_id"])
        row_metadata.append({
            "video_id": video_id,
            "segment_index": row["segment_index"],
            "class_id": row["class_id"],
            "start_frame": row["start_frame"],
            "end_frame": row["end_frame"],
            "split": row["fold"],
        })
    X = np.vstack(X_rows).astype(np.float32)
    y = np.asarray(y_rows, dtype=np.int64)
    if X.shape[1] != hof_feature_length(config) or not np.isfinite(X).all():
        raise ValueError(f"{video_id}: invalid HOF matrix shape/values {X.shape}")
    save_video_cache(
        cache_path, signature, expected_keys, X, y, diagnostics,
        compressed=bool(config["cache"].get("compressed", True)),
    )
    return X, y, row_metadata, diagnostics


def extract_dataset(
    examples: list[dict[str, Any]],
    config: dict[str, Any],
    logger: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    fingerprint = feature_fingerprint(config)
    X_blocks = []
    y_blocks = []
    metadata = []
    diagnostics = []
    totals = defaultdict(float)
    cache_hits = 0
    grouped = [(key, list(group)) for key, group in groupby(examples, key=lambda row: row["video_id"])]
    started = time.perf_counter()
    bar = tqdm(
        grouped, desc="Відео / HOF", unit="відео",
        disable=not config.get("runtime", {}).get("progress", True),
    )
    for video_id, rows in bar:
        try:
            X, y, sample_meta, diag = extract_video_block(rows, config, logger, fingerprint)
        except Exception as exc:
            logger.error("No cache committed for failed video %s: %s", video_id, exc)
            raise
        X_blocks.append(X)
        y_blocks.append(y)
        metadata.extend(sample_meta)
        diagnostics.append(diag)
        for key in ("decode_seconds", "preprocess_seconds", "flow_hof_seconds", "cache_read_seconds"):
            totals[key] += float(diag.get(key, 0.0) or 0.0)
        cache_hits += int(diag["cache_status"] == "hit")
        bar.set_postfix(cache=f"{cache_hits}/{len(diagnostics)}")
    wall_seconds = time.perf_counter() - started
    X_all = np.vstack(X_blocks).astype(np.float32)
    y_all = np.concatenate(y_blocks).astype(np.int64)
    timing = {
        "feature_extraction_wall_seconds": wall_seconds,
        "video_decode_seconds": totals["decode_seconds"],
        "grayscale_resize_seconds": totals["preprocess_seconds"],
        "farneback_hof_seconds": totals["flow_hof_seconds"],
        "cache_read_seconds": totals["cache_read_seconds"],
        "cache_hit_videos": cache_hits,
        "cache_miss_videos": len(diagnostics) - cache_hits,
        "video_count": len(diagnostics),
        "segment_count": len(metadata),
        "feature_fingerprint": fingerprint,
    }
    logger.info(
        "Feature block complete: %d segments x %d HOF features; cache hits %d/%d; wall %.2fs",
        *X_all.shape, cache_hits, len(diagnostics), wall_seconds,
    )
    return X_all, y_all, metadata, timing, diagnostics


def create_run_dir(config: dict[str, Any], name: str | None = None, smoke: bool = False) -> Path:
    base = resolve_path(config["runtime"]["output_dir"])
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = name or ("smoke" if smoke else "run")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    path = base / f"{stamp}_{safe}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def class_name_map(path: Path) -> dict[int, str]:
    return {int(row["id"]): row["gesture"] for row in read_csv(path)}


def save_metrics(
    output_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: list[int],
    class_names: dict[int, str],
    timing: dict[str, Any],
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    labels = [class_names.get(class_id, str(class_id)) for class_id in class_ids]
    report_dict = classification_report(
        y_true, y_pred, labels=class_ids, target_names=labels, output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        y_true, y_pred, labels=class_ids, target_names=labels, zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "sample_count": int(len(y_true)),
        "class_ids": class_ids,
        "class_sample_counts": {str(cid): int(np.sum(y_true == cid)) for cid in class_ids},
        "per_class": {
            str(cid): report_dict[class_names.get(cid, str(cid))]
            for cid in class_ids
        },
        "timing": timing,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "classification_report.json").write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    with (output_dir / "confusion_matrix.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *labels])
        for class_id, values in zip(class_ids, cm):
            writer.writerow([class_names.get(class_id, str(class_id)), *values.tolist()])
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_ids)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(class_ids)), labels)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    ax.set_title("Confusion matrix — HOF + SVM")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics


def write_predictions(path: Path, metadata: list[dict[str, Any]], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    fields = ["video_id", "segment_index", "class_id", "start_frame", "end_frame", "split", "predicted_class_id", "correct"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, truth, prediction in zip(metadata, y_true, y_pred):
            writer.writerow({
                **row,
                "split": row.get("split", ""),
                "predicted_class_id": int(prediction),
                "correct": bool(truth == prediction),
            })


def write_video_diagnostics(path: Path, diagnostics: list[dict[str, Any]]) -> None:
    fields = [
        "video_id", "video_path", "expected_frames", "decoded_frames", "frame_count_match",
        "ffmpeg_warning_lines", "decode_seconds", "preprocess_seconds", "flow_hof_seconds",
        "cache_read_seconds", "cache_status", "error",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(diagnostics)


def prediction_timing(model: Any, X: np.ndarray, repeats: int = 3) -> dict[str, float | str]:
    model.predict(X[:1])
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        model.predict(X)
        durations.append(time.perf_counter() - started)
    batch = float(np.mean(durations))
    return {
        "svm_prediction_batch_seconds_mean": batch,
        "svm_seconds_per_segment_mean": batch / max(1, len(X)),
        "svm_segments_per_second": len(X) / batch if batch else 0.0,
        "classification_timing_scope": "SVM prediction only; HOF extraction is reported separately",
    }


def peak_rss_bytes() -> int | None:
    try:
        # macOS reports ru_maxrss in bytes; Linux reports KiB.
        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value if platform.system() == "Darwin" else value * 1024
    except Exception:
        return None


def environment_info() -> dict[str, Any]:
    import cv2
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }


def test_evaluation_lock_path(model_path: Path) -> Path:
    return model_path.parent / "official_test_evaluation_started.lock"


def acquire_official_test_lock(model_path: Path, run_id: str | None) -> Path:
    lock = test_evaluation_lock_path(model_path)
    payload = {
        "model": str(model_path),
        "run_id": run_id,
        "test_evaluation_started_at": datetime.now().isoformat(),
        "note": "This lock prevents repeated official-test evaluation for the same run.",
    }
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Official test evaluation already started for this model ({lock}). "
            "Do not rerun; inspect the previous evaluation artifacts."
        ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    return lock
