from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import tempfile
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, Sampler

ROOT = Path(__file__).resolve().parents[2]

from src.ipnhands import iter_handsh_frames, read_annotation_file, sample_frame_indices


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_runtime_keys(config: dict[str, Any], split: str) -> None:
    runtime = config.get("runtime", {})
    for key in (f"expected_{split}_videos", f"expected_{split}_segments"):
        if key not in runtime or int(runtime[key]) <= 0:
            raise ValueError(f"[runtime].{key} must be configured as a positive integer")


def load_split_examples(config: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Load gesture-only segment metadata; train/validation only use official-train videos."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split: {split}")
    validate_runtime_keys(config, split)
    assignments = {
        row["video_id"]: row
        for row in read_csv(resolve_path(config["data"]["split_file"]))
    }
    if len(assignments) == 0:
        raise ValueError("split file is empty")
    gesture_ids = set(map(int, config["data"]["gesture_class_ids"]))
    examples = []
    for row in read_csv(resolve_path(config["data"]["manifest"])):
        video_id = row["video_id"]
        assignment = assignments.get(video_id)
        if assignment is None:
            raise ValueError(f"manifest video missing from split file: {video_id}")
        if assignment["proposed_train_val_test"] != split:
            continue
        official = assignment["official_split"]
        if split in {"train", "validation"} and official != "train":
            raise RuntimeError(f"split leakage guard: {video_id} is not in official train")
        if split == "test" and official != "test":
            raise RuntimeError(f"test split contains non-test video {video_id}")
        class_id = int(row["class_id"])
        if class_id not in gesture_ids or row["segment_validation_status"] != "ok":
            continue
        examples.append({
            "video_id": video_id,
            "video_path": resolve_path(row["video_path"]),
            "annotation_path": resolve_path(row["annotation_path"]),
            "class_id": class_id,
            "label": map_gesture_label(class_id, config),
            "segment_index": int(row["segment_index"]),
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "official_split": official,
        })
    examples.sort(key=lambda item: (item["video_id"], item["segment_index"]))
    expected_segments = int(config["runtime"][f"expected_{split}_segments"])
    expected_videos = int(config["runtime"][f"expected_{split}_videos"])
    actual_videos = len({item["video_id"] for item in examples})
    if len(examples) != expected_segments or actual_videos != expected_videos:
        raise ValueError(
            f"{split} fold mismatch: {actual_videos}/{expected_videos} videos, "
            f"{len(examples)}/{expected_segments} segments"
        )
    # Annotation source consistency is checked only for the requested split.
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in examples:
        by_video[item["video_id"]].append(item)
    for video_id, video_examples in by_video.items():
        annotation_path = video_examples[0]["annotation_path"]
        if not annotation_path.is_file():
            raise FileNotFoundError(f"missing HandS annotation: {annotation_path}")
        annotations = read_annotation_file(annotation_path, class_ids=range(15))
        for item in video_examples:
            index = item["segment_index"]
            if index < 0 or index >= len(annotations):
                raise ValueError(f"annotation index out of bounds for {video_id}:{index}")
            annotation = annotations[index]
            if (annotation.class_id, annotation.start_frame, annotation.end_frame) != (
                item["class_id"], item["start_frame"], item["end_frame"]
            ):
                raise ValueError(f"manifest/HandS annotation mismatch for {video_id}:{index}")
    return examples


def validate_manifest_split_metadata(config: dict[str, Any], split: str) -> dict[str, Any]:
    """Validate fold counts/classes from CSV metadata only; never opens video frames."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split: {split}")
    validate_runtime_keys(config, split)
    split_rows = read_csv(resolve_path(config["data"]["split_file"]))
    assignments = {row["video_id"]: row for row in split_rows}
    selected = {
        video_id for video_id, row in assignments.items()
        if row["proposed_train_val_test"] == split
    }
    expected_videos = int(config["runtime"][f"expected_{split}_videos"])
    expected_segments = int(config["runtime"][f"expected_{split}_segments"])
    if len(selected) != expected_videos:
        raise ValueError(
            f"{split} split video metadata count mismatch: {len(selected)}/{expected_videos}"
        )

    gesture_ids = set(map(int, config["data"]["gesture_class_ids"]))
    if gesture_ids != set(range(1, 15)):
        raise ValueError("gesture_class_ids must contain exactly IDs 1..14")
    records = [
        row for row in read_csv(resolve_path(config["data"]["manifest"]))
        if row["video_id"] in selected
    ]
    for row in records:
        assignment = assignments[row["video_id"]]
        expected_official = "test" if split == "test" else "train"
        if assignment["official_split"] != expected_official:
            raise ValueError(f"{split} assignment has wrong official split: {row['video_id']}")

    eligible = [
        row for row in records
        if row["segment_validation_status"] == "ok"
        and int(row["class_id"]) in gesture_ids
    ]
    class_ids = sorted({int(row["class_id"]) for row in eligible})
    eligible_video_count = len({row["video_id"] for row in eligible})
    if len(eligible) != expected_segments or eligible_video_count != expected_videos:
        raise ValueError(
            f"{split} manifest fold mismatch: {eligible_video_count}/{expected_videos} videos, "
            f"{len(eligible)}/{expected_segments} gesture segments"
        )
    if set(class_ids) != gesture_ids:
        raise ValueError(f"{split} manifest does not contain all configured gesture classes")
    for row in eligible:
        start, end = int(row["start_frame"]), int(row["end_frame"])
        if start < 1 or end < start:
            raise ValueError(f"invalid HandS 1-based inclusive bounds for {row['video_id']}")
    excluded_nog = sum(
        row["segment_validation_status"] == "ok" and int(row["class_id"]) == 0
        for row in records
    )
    return {
        "manifest_rows_examined": len(records),
        "eligible_videos": eligible_video_count,
        "eligible_segments": len(eligible),
        "gesture_class_ids": class_ids,
        "excluded_nog_segments": excluded_nog,
        "frames_loaded": False,
    }


def validate_input_files(config: dict[str, Any], split: str = "train") -> dict[str, int]:
    """Check dataset files and counts; for test inspect only video IDs and paths."""
    required = {
        "manifest": config["data"]["manifest"],
        "split_file": config["data"]["split_file"],
        "classes_file": config["data"]["classes_file"],
    }
    for key, value in required.items():
        path = resolve_path(value)
        if not path.is_file() or not os.access(path, os.R_OK):
            raise FileNotFoundError(f"required {key} file unavailable: {path}")
    video_root = resolve_path(config["data"]["video_root"])
    if not video_root.is_dir() or not os.access(video_root, os.R_OK | os.X_OK):
        raise FileNotFoundError(f"video directory unavailable: {video_root}")

    validate_runtime_keys(config, split)
    split_rows = read_csv(resolve_path(config["data"]["split_file"]))
    assignments = {row["video_id"]: row for row in split_rows}
    wrong_official = [
        row["video_id"] for row in split_rows
        if row["proposed_train_val_test"] == split
        and row["official_split"] != ("test" if split == "test" else "train")
    ]
    if wrong_official:
        raise ValueError(f"{split} assignment contains wrong official split IDs: {wrong_official[:5]}")
    selected = {
        video_id for video_id, row in assignments.items()
        if row["proposed_train_val_test"] == split
    }
    expected_videos = int(config["runtime"][f"expected_{split}_videos"])
    if len(selected) != expected_videos:
        raise ValueError(f"{split} split video metadata count mismatch: {len(selected)}/{expected_videos}")

    paths: dict[str, Path] = {}
    annotation_paths: dict[str, Path] = {}
    for row in read_csv(resolve_path(config["data"]["manifest"])):
        video_id = row["video_id"]
        if video_id in selected:
            paths.setdefault(video_id, resolve_path(row["video_path"]))
            annotation_paths.setdefault(video_id, resolve_path(row["annotation_path"]))
    missing_ids = selected - paths.keys()
    missing_files = [str(path) for path in paths.values() if not path.is_file()]
    if missing_ids or missing_files:
        raise FileNotFoundError(
            f"{split} video paths unavailable; IDs={sorted(missing_ids)[:5]}, files={missing_files[:5]}"
        )
    missing_annotations = [str(path) for path in annotation_paths.values() if not path.is_file()]
    if missing_annotations:
        raise FileNotFoundError(f"{split} annotation files unavailable: {missing_annotations[:5]}")
    return {"videos": len(paths), "video_files": len(paths), "annotation_files": len(annotation_paths)}


def frame_cache_fingerprint(config: dict[str, Any]) -> str:
    keys = {
        "preprocessing": config["preprocessing"],
        "algorithm_version": config["cache"]["algorithm_version"],
    }
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()


def validate_spatial_resize(config: dict[str, Any]) -> dict[str, Any]:
    prep = config["preprocessing"]
    mode = prep.get("resize_mode", "stretch")
    if mode not in {"stretch", "letterbox"}:
        raise ValueError(f"unsupported resize_mode: {mode}")
    padding = prep.get("padding_rgb", [114, 114, 114]) if mode == "letterbox" else None
    if mode == "letterbox":
        if len(padding) != 3 or any(int(value) < 0 or int(value) > 255 for value in padding):
            raise ValueError("padding_rgb must be three integer channel values in [0,255]")
        padding = [int(value) for value in padding]
    return {
        "mode": mode,
        "target_width": int(prep["width"]),
        "target_height": int(prep["height"]),
        "preserve_aspect_ratio": mode == "letterbox",
        "padding_rgb": padding,
        "interpolation": prep.get("resize_interpolation", "bilinear"),
    }


def resize_rgb_letterbox(
    frame_rgb: np.ndarray,
    target_width: int,
    target_height: int,
    padding_rgb: tuple[int, int, int] | list[int] = (114, 114, 114),
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
        raise ValueError("letterbox expects one uint8 RGB image with shape (H,W,3)")
    if target_width < 1 or target_height < 1:
        raise ValueError("letterbox target dimensions must be positive")
    if len(padding_rgb) != 3 or any(int(value) < 0 or int(value) > 255 for value in padding_rgb):
        raise ValueError("padding_rgb must contain three values in [0,255]")

    source_height, source_width = frame_rgb.shape[:2]
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, min(target_width, int(round(source_width * scale))))
    resized_height = max(1, min(target_height, int(round(source_height * scale))))
    resized = cv2.resize(frame_rgb, (resized_width, resized_height), interpolation=interpolation)

    canvas = np.empty((target_height, target_width, 3), dtype=np.uint8)
    canvas[...] = tuple(int(value) for value in padding_rgb)
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


def map_gesture_label(class_id: int, config: dict[str, Any]) -> int:
    allowed = set(map(int, config["data"]["gesture_class_ids"]))
    if class_id not in allowed:
        raise ValueError(f"class {class_id} is not a configured gesture class (NOG is excluded)")
    return class_id - 1


def validate_photometric_augmentation(config: dict[str, Any]) -> dict[str, Any]:
    settings = config.get("augmentation")
    if settings is None or not bool(settings.get("enabled", False)):
        return {"enabled": False, "train_only": True}
    if not bool(settings.get("shared_across_clip", False)):
        raise ValueError("photometric augmentation must share factors across all frames in a clip")
    result = {
        "enabled": True,
        "train_only": True,
        "brightness_delta": float(settings["brightness_delta"]),
        "contrast_delta": float(settings["contrast_delta"]),
        "saturation_delta": float(settings["saturation_delta"]),
        "shared_across_clip": True,
        "applied_before_normalization": True,
        "cache_contains_augmented_frames": False,
    }
    for key in ("brightness_delta", "contrast_delta", "saturation_delta"):
        value = result[key]
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"augmentation {key} must be between 0 and 1")
    return result


def photometric_augment_clip(clip: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    if clip.ndim != 4 or clip.shape[-1] != 3 or clip.dtype != np.uint8:
        raise ValueError("photometric augmentation expects uint8 RGB clip with shape (T,H,W,3)")
    settings = validate_photometric_augmentation(config)
    if not settings["enabled"]:
        return clip.copy()

    # Draw once per gesture clip, then reuse the same factors for every frame.
    brightness = random.uniform(1.0 - settings["brightness_delta"], 1.0 + settings["brightness_delta"])
    contrast = random.uniform(1.0 - settings["contrast_delta"], 1.0 + settings["contrast_delta"])
    saturation = random.uniform(1.0 - settings["saturation_delta"], 1.0 + settings["saturation_delta"])
    output = np.empty_like(clip)
    for time_index, frame in enumerate(clip):
        image = Image.fromarray(frame)
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        image = ImageEnhance.Color(image).enhance(saturation)
        output[time_index] = np.asarray(image, dtype=np.uint8)
    return output


def rgb_clip_to_tensor(clip: np.ndarray, config: dict[str, Any], augment: bool = False) -> torch.Tensor:
    expected = (
        int(config["preprocessing"]["sample_count"]),
        int(config["preprocessing"]["height"]),
        int(config["preprocessing"]["width"]),
        3,
    )
    if clip.shape != expected or clip.dtype != np.uint8:
        raise ValueError(f"RGB clip must be uint8 with shape {expected}, got {clip.shape}/{clip.dtype}")
    if augment and config.get("augmentation", {}).get("enabled", False):
        clip = photometric_augment_clip(clip, config)
    tensor = torch.from_numpy(np.array(clip, copy=True)).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    mean = torch.tensor(config["preprocessing"]["normalize_mean"], dtype=tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(config["preprocessing"]["normalize_std"], dtype=tensor.dtype).view(1, 3, 1, 1)
    tensor.sub_(mean).div_(std)
    return tensor


def _video_signature(video_path: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> str:
    stat = video_path.stat()
    payload = {
        "video_id": rows[0]["video_id"],
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "segments": [[r["segment_index"], r["start_frame"], r["end_frame"]] for r in rows],
        "fingerprint": frame_cache_fingerprint(config),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class HandSSequenceDataset(Dataset):
    """Lazy per-video RGB frame cache; in-memory frame arrays are kept in a bounded LRU."""

    def __init__(
        self,
        examples: list[dict[str, Any]],
        config: dict[str, Any],
        logger: logging.Logger,
        smoke: bool = False,
        training: bool = False,
    ) -> None:
        self.examples = examples
        self.config = config
        self.logger = logger
        self.smoke = smoke
        self.training = bool(training)
        self.groups: dict[str, list[int]] = defaultdict(list)
        self.local_indices: dict[int, int] = {}
        for index, item in enumerate(examples):
            self.groups[item["video_id"]].append(index)
        for indices in self.groups.values():
            indices.sort(key=lambda i: examples[i]["segment_index"])
            for local, global_index in enumerate(indices):
                self.local_indices[global_index] = local
        cache_root = resolve_path(config["cache"]["directory"]) / frame_cache_fingerprint(config)
        self.cache_dir = cache_root / "smoke" if smoke else cache_root / "full"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_memory_videos = max(1, int(config["cache"]["memory_cache_videos"]))
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()
        self.preprocessing_seconds = 0.0
        self.cache_hits = 0
        self.cache_misses = 0

    def __len__(self) -> int:
        return len(self.examples)

    def _cache_path(self, video_id: str) -> Path:
        key = hashlib.sha1(video_id.encode()).hexdigest()[:16]
        return self.cache_dir / f"{key}.npz"

    def _load_or_build_video(self, video_id: str) -> np.ndarray:
        if video_id in self._memory:
            self._memory.move_to_end(video_id)
            return self._memory[video_id]
        global_indices = self.groups[video_id]
        rows = [self.examples[i] for i in global_indices]
        cache_path = self._cache_path(video_id)
        signature = _video_signature(rows[0]["video_path"], rows, self.config)
        frames = None
        if cache_path.is_file():
            try:
                with np.load(cache_path, allow_pickle=False) as archive:
                    metadata = json.loads(str(archive["metadata"].item()))
                    candidate = archive["frames_rgb"].astype(np.uint8, copy=False)
                    expected = (
                        len(rows),
                        int(self.config["preprocessing"]["sample_count"]),
                        int(self.config["preprocessing"]["height"]),
                        int(self.config["preprocessing"]["width"]),
                        3,
                    )
                    if metadata.get("signature") == signature and candidate.shape == expected:
                        frames = candidate.copy()
                        self.cache_hits += 1
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                frames = None
        if frames is None:
            started = __import__("time").perf_counter()
            frames = self._extract_video(rows)
            metadata = {"signature": signature, "video_id": video_id, "segment_indices": [r["segment_index"] for r in rows]}
            temp = cache_path.with_suffix(".npz.tmp")
            try:
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata)), frames_rgb=frames)
                os.replace(temp, cache_path)
            finally:
                if temp.exists():
                    temp.unlink()
            self.preprocessing_seconds += __import__("time").perf_counter() - started
            self.cache_misses += 1
        self._memory[video_id] = frames
        self._memory.move_to_end(video_id)
        while len(self._memory) > self.max_memory_videos:
            self._memory.popitem(last=False)
        return frames

    def _extract_video(self, rows: list[dict[str, Any]]) -> np.ndarray:
        prep = self.config["preprocessing"]
        sample_count = int(prep["sample_count"])
        width, height = int(prep["width"]), int(prep["height"])
        resize_metadata = validate_spatial_resize({"preprocessing": prep})
        resize_mode = resize_metadata["mode"]
        padding_rgb = resize_metadata["padding_rgb"]
        output = np.zeros((len(rows), sample_count, height, width, 3), dtype=np.uint8)
        destinations: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for local, row in enumerate(rows):
            indices = sample_frame_indices(row["start_frame"], row["end_frame"], sample_count)
            for time_index, frame_index in enumerate(indices):
                destinations[frame_index].append((local, time_index))
        missing_indices = set(destinations)
        diagnostics: dict[str, Any] = {}
        stream = iter_handsh_frames(rows[0]["video_path"])
        try:
            for frame_index, bgr in stream:
                targets = destinations.get(frame_index)
                if not targets:
                    continue
                interpolation = cv2.INTER_LINEAR
                if resize_mode == "letterbox":
                    rgb_source = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb = resize_rgb_letterbox(
                        rgb_source, width, height, padding_rgb=padding_rgb,
                        interpolation=interpolation,
                    )
                else:
                    resized = cv2.resize(bgr, (width, height), interpolation=interpolation)
                    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                for local, time_index in targets:
                    output[local, time_index] = rgb
                missing_indices.discard(frame_index)
        finally:
            stream.close()
        if missing_indices:
            raise RuntimeError(
                f"HandS fps=30 timeline did not provide sampled frame indices: {sorted(missing_indices)[:8]}"
            )
        return output

    def __getitem__(self, index: int):
        item = self.examples[index]
        video_frames = self._load_or_build_video(item["video_id"])
        clip = video_frames[self.local_indices[index]]
        tensor = rgb_clip_to_tensor(clip, self.config, augment=self.training)
        return tensor, int(item["label"]), item["video_id"], int(item["segment_index"])


class VideoGroupedSampler(Sampler[int]):
    """Shuffle videos each epoch while keeping a video's segments contiguous for cache locality."""

    def __init__(self, dataset: HandSSequenceDataset, seed: int) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        video_ids = list(self.dataset.groups)
        rng.shuffle(video_ids)
        for video_id in video_ids:
            indices = list(self.dataset.groups[video_id])
            rng.shuffle(indices)
            yield from indices

    def __len__(self) -> int:
        return len(self.dataset)


def select_smoke_examples(examples: list[dict[str, Any]], config: dict[str, Any], split: str) -> list[dict[str, Any]]:
    smoke = config["smoke"]
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in examples:
        by_class[item["class_id"]].append(item)
    per_class = int(smoke[f"{split}_segments_per_class"])
    rng = random.Random(int(config["training"]["seed"]) + (1 if split == "validation" else 0))
    selected = []
    for class_id in map(int, smoke["classes"]):
        candidates = list(by_class[class_id])
        if len(candidates) < per_class:
            raise ValueError(f"not enough {split} items for smoke class {class_id}")
        rng.shuffle(candidates)
        selected.extend(candidates[:per_class])
    return sorted(selected, key=lambda item: (item["video_id"], item["segment_index"]))
