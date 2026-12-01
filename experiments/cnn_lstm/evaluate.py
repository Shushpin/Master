from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cnn_lstm.common import (
    choose_device, configure_logging, create_run_dir, environment_info,
    load_class_names, synchronize, write_json, write_predictions,
    write_validation_artifacts,
)
from experiments.cnn_lstm.dataset import (
    HandSSequenceDataset, load_split_examples, read_csv, resolve_path,
    validate_input_files, validate_manifest_split_metadata,
)
from experiments.cnn_lstm.model import MobileNetV3SmallLSTM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved CNN + LSTM checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(HERE / "config.toml"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--preflight", action="store_true", help="Check checkpoint/config/files without examples, features, inference, or lock.")
    parser.add_argument("--confirm-official-test", action="store_true")
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def load_checkpoint(path: Path) -> dict:
    if not path.is_file() or not os.access(path, os.R_OK):
        raise FileNotFoundError(f"checkpoint unavailable: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model_state_dict", "config", "class_ids", "run_id"}
    missing = sorted(required - set(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
    if missing:
        raise ValueError(f"checkpoint is missing fields: {missing}")
    if not callable(getattr(checkpoint, "get", None)):
        raise ValueError("checkpoint must be a mapping")
    return checkpoint


def validate_config_compatibility(cli_config: dict, saved_config: dict) -> None:
    for section in ("data", "preprocessing", "model"):
        if cli_config.get(section) != saved_config.get(section):
            raise ValueError(f"CLI config section [{section}] differs from the checkpoint config")


def build_model(checkpoint: dict, num_classes: int) -> MobileNetV3SmallLSTM:
    cfg = checkpoint["config"]["model"]
    if cfg.get("architecture") != "mobilenet_v3_small_lstm":
        raise ValueError("unsupported checkpoint architecture")
    if int(cfg["num_classes"]) != num_classes:
        raise ValueError("checkpoint class count and model config differ")
    model = MobileNetV3SmallLSTM(
        num_classes=num_classes,
        hidden_size=int(cfg["hidden_size"]),
        lstm_layers=int(cfg["lstm_layers"]),
        dropout=float(cfg["dropout"]),
        pretrained=False,
        freeze_backbone=bool(cfg.get("freeze_backbone", True)),
        unfreeze_last_feature_blocks=int(cfg.get("unfreeze_last_feature_blocks", 0)),
        freeze_batchnorm_stats=bool(cfg.get("freeze_batchnorm_stats", False)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def preflight(checkpoint_path: Path, checkpoint: dict, config: dict, split: str) -> dict:
    runtime = config.get("runtime", {})
    required_runtime = (f"expected_{split}_videos", f"expected_{split}_segments")
    missing = [key for key in required_runtime if key not in runtime]
    if missing:
        raise ValueError(f"runtime is missing required key(s): {', '.join(missing)}")
    if any(int(runtime[key]) <= 0 for key in required_runtime):
        raise ValueError("runtime expected counts must be positive")
    if split == "test" and checkpoint.get("smoke", False):
        raise ValueError("smoke checkpoints cannot be evaluated on official test")
    class_ids = list(map(int, checkpoint["class_ids"]))
    if class_ids != list(range(1, 15)):
        raise ValueError("checkpoint must contain gesture class IDs 1..14")
    if list(map(int, config["data"].get("gesture_class_ids", []))) != class_ids:
        raise ValueError("selected config gesture classes do not match checkpoint class IDs")
    preprocessing = config["preprocessing"]
    expected_preprocessing = {
        "timeline_fps": 30, "sample_count": 12, "indexing": "1-based-inclusive",
        "width": 112, "height": 112, "resize_mode": "letterbox",
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    }
    for key, value in expected_preprocessing.items():
        if preprocessing.get(key) != value:
            raise ValueError(f"CNN-LSTM 05 preprocessing mismatch for {key}")
    expected_shape = [
        int(preprocessing["sample_count"]), 3,
        int(preprocessing["height"]), int(preprocessing["width"]),
    ]
    if checkpoint["config"].get("preprocessing") != preprocessing:
        raise ValueError("checkpoint preprocessing config does not match the selected config")
    if config["model"].get("architecture") != "mobilenet_v3_small_lstm" or int(config["model"].get("num_classes", -1)) != 14:
        raise ValueError("selected config is not the expected 14-class CNN-LSTM architecture")
    if config["augmentation"].get("enabled") is not True:
        raise ValueError("CNN-LSTM 05 training augmentation configuration is missing")
    if not isinstance(checkpoint.get("training_video_ids"), list) or not checkpoint["training_video_ids"]:
        raise ValueError("checkpoint is missing the training video IDs required for leakage checks")
    model = build_model(checkpoint, len(class_ids))
    state_dim = checkpoint["model_state_dict"]["classifier.weight"].shape[0]
    if int(state_dim) != 14:
        raise ValueError("checkpoint classifier output dimension is not 14")
    files = validate_input_files(config, split)
    manifest_metadata = validate_manifest_split_metadata(config, split)
    class_names = load_class_names(config["data"]["classes_file"])
    if len(class_names) != 14:
        raise ValueError(f"classes file must define 14 gesture names, found {len(class_names)}")
    device = choose_device(config["training"]["device"])
    assignments = read_csv(resolve_path(config["data"]["split_file"]))
    eval_video_ids = {
        row["video_id"] for row in assignments
        if row["proposed_train_val_test"] == split
    }
    overlap = set(checkpoint["training_video_ids"]) & eval_video_ids
    if overlap:
        raise ValueError(f"preflight detects train/evaluation video overlap: {sorted(overlap)[:5]}")
    output = resolve_path(config["runtime"]["output_dir"])
    output_probe = output if output.exists() else output.parent
    if not output_probe.is_dir() or not os.access(output_probe, os.W_OK | os.X_OK):
        raise PermissionError(f"evaluation output location is unavailable/not writable: {output_probe}")
    cache = resolve_path(config["cache"]["directory"])
    cache_probe = cache if cache.exists() else cache.parent
    if not cache_probe.is_dir() or not os.access(cache_probe, os.W_OK | os.X_OK):
        raise PermissionError(f"evaluation frame-cache location is unavailable/not writable: {cache_probe}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not available in PATH")
    if not checkpoint_path.parent.is_dir() or not os.access(checkpoint_path.parent, os.W_OK | os.X_OK):
        raise PermissionError("checkpoint directory is not writable for the one-time test lock")
    lock_path = checkpoint_path.parent / "official_test_evaluation_started.lock"
    return {
        "checkpoint": str(checkpoint_path),
        "run_id": checkpoint["run_id"],
        "split": split,
        "expected_videos": int(runtime[required_runtime[0]]),
        "expected_segments": int(runtime[required_runtime[1]]),
        "video_files_checked": files["video_files"],
        "annotation_files_checked": files["annotation_files"],
        "manifest_metadata": manifest_metadata,
        "training_video_overlap": 0,
        "input_shape": expected_shape,
        "class_count": len(class_ids),
        "class_names_checked": len(class_names),
        "device": str(device),
        "inference_augmentation_enabled": False,
        "saved_train_augmentation_enabled": bool(config["augmentation"].get("enabled", False)),
        "state_dict_loaded_strictly": True,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "lock_status": "present" if lock_path.exists() else "not present",
    }


def acquire_lock(checkpoint_path: Path) -> Path:
    lock = checkpoint_path.parent / "official_test_evaluation_started.lock"
    payload = {
        "checkpoint": str(checkpoint_path),
        "started_at": datetime.now().isoformat(),
        "note": "One-time official test evaluation lock; preserve after the attempt.",
    }
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Official test lock already exists: {lock}") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    return lock


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint = load_checkpoint(checkpoint_path)
    saved_config = checkpoint["config"]
    validate_config_compatibility(config, saved_config)
    config = saved_config
    info = preflight(checkpoint_path, checkpoint, config, args.split)
    if args.preflight:
        print("CNN_LSTM_PREFLIGHT=" + json.dumps(info, ensure_ascii=False, sort_keys=True))
        print("NO_TEST_EXAMPLES_LOADED=1; NO_FEATURES_EXTRACTED=1; NO_INFERENCE=1; NO_LOCK_CREATED=1")
        return 0
    if args.split == "test":
        if not args.confirm_official_test:
            raise SystemExit("Official test access requires --confirm-official-test.")
        if checkpoint.get("smoke", False):
            raise SystemExit("A smoke checkpoint cannot be evaluated on official test.")

    # Validate split/annotation metadata before committing the one-time test lock.
    examples = load_split_examples(config, args.split)
    train_video_ids = set(checkpoint.get("training_video_ids", []))
    overlap = train_video_ids & {item["video_id"] for item in examples}
    if overlap:
        raise RuntimeError(f"evaluation split overlaps training videos: {sorted(overlap)[:5]}")
    lock = acquire_lock(checkpoint_path) if args.split == "test" else None
    device = choose_device(config["training"]["device"])
    model = build_model(checkpoint, len(checkpoint["class_ids"])).to(device).eval()
    dataset = HandSSequenceDataset(
        examples, config, configure_logging(), smoke=False, training=False
    )
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False,
                        num_workers=int(config["training"]["num_workers"]), pin_memory=False)
    logger = configure_logging()
    if lock:
        logger.warning("Official test lock acquired: %s", lock)
    truth: list[int] = []
    predictions: list[int] = []
    preprocessing_seconds = inference_seconds = transfer_seconds = 0.0
    iterator = iter(loader)
    with torch.inference_mode():
        while True:
            data_started = time.perf_counter()
            try:
                frames, labels, _, _ = next(iterator)
            except StopIteration:
                break
            preprocessing_seconds += time.perf_counter() - data_started
            transfer_started = time.perf_counter()
            frames = frames.to(device)
            synchronize(device)
            transfer_seconds += time.perf_counter() - transfer_started
            inference_started = time.perf_counter()
            logits = model(frames)
            synchronize(device)
            inference_seconds += time.perf_counter() - inference_started
            truth.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    run_dir = create_run_dir(config, f"evaluation_{args.split}_{checkpoint['run_id']}")
    class_names = load_class_names(config["data"]["classes_file"])
    payload = write_validation_artifacts(run_dir / args.split, truth, predictions, class_names)
    write_predictions(run_dir / f"{args.split}_predictions.csv", examples, predictions)
    metadata = {
        "checkpoint": str(checkpoint_path), "run_id": checkpoint["run_id"],
        "split": args.split, "sample_count": len(examples),
        "official_test_access_confirmed": bool(args.split == "test" and args.confirm_official_test),
        "preprocessing_seconds": preprocessing_seconds,
        "device_transfer_seconds": transfer_seconds,
        "model_inference_seconds": inference_seconds,
        "model_inference_latency_ms_per_segment": inference_seconds / max(len(examples), 1) * 1000,
        "environment": environment_info(device),
        "metrics": {"accuracy": payload["accuracy"], "macro_f1": payload["macro_f1"]},
    }
    write_json(run_dir / "evaluation_metadata.json", metadata)
    if args.split == "test":
        write_json(checkpoint_path.parent / "official_test_evaluation_completed.json", {
            "evaluation_dir": str(run_dir), "completed_at": datetime.now().isoformat(),
        })
    print(f"EVALUATION_DIR={run_dir}")
    print(f"ACCURACY={payload['accuracy']:.6f}; MACRO_F1={payload['macro_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
