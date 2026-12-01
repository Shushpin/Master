from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cnn_lstm.common import (
    checkpoint_weight_path, choose_device, configure_logging, create_run_dir,
    environment_info, load_class_names, seed_everything, seed_worker, synchronize, write_json,
    write_predictions, write_validation_artifacts,
)
from experiments.cnn_lstm.dataset import (
    HandSSequenceDataset, VideoGroupedSampler, load_split_examples,
    resolve_path, select_smoke_examples, validate_input_files,
    validate_photometric_augmentation, validate_spatial_resize,
)
from experiments.cnn_lstm.model import MobileNetV3SmallLSTM
from experiments.cnn_lstm.losses import build_loss_function
from experiments.cnn_lstm.optim import build_optimizer


def load_config(path: str | Path) -> dict:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN + LSTM on segmented IPN HandS gestures.")
    parser.add_argument("--config", default=str(HERE / "config.toml"))
    parser.add_argument("--preflight", action="store_true", help="Validate dependencies and train/validation metadata only.")
    parser.add_argument("--smoke", action="store_true", help="Run a small train/validation pipeline smoke.")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def _epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    truth: list[int] = []
    predictions: list[int] = []
    loss_sum = 0.0
    data_seconds = compute_seconds = transfer_seconds = 0.0
    iterator = iter(loader)
    while True:
        start_data = time.perf_counter()
        try:
            frames, labels, _, _ = next(iterator)
        except StopIteration:
            break
        data_seconds += time.perf_counter() - start_data
        transfer_started = time.perf_counter()
        frames = frames.to(device)
        labels = labels.to(device)
        synchronize(device)
        transfer_seconds += time.perf_counter() - transfer_started
        start_compute = time.perf_counter()
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(frames)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                if scaler is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), scaler)
                optimizer.step()
        synchronize(device)
        compute_seconds += time.perf_counter() - start_compute
        loss_sum += float(loss.detach().cpu()) * len(labels)
        truth.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
    return {
        "loss": loss_sum / max(len(truth), 1),
        "truth": truth,
        "predictions": predictions,
        "data_preprocessing_seconds": data_seconds,
        "device_transfer_seconds": transfer_seconds,
        "model_compute_seconds": compute_seconds,
    }



def build_model_from_config(config: dict, pretrained: bool) -> MobileNetV3SmallLSTM:
    model_cfg = config["model"]
    return MobileNetV3SmallLSTM(
        num_classes=int(model_cfg["num_classes"]),
        hidden_size=int(model_cfg["hidden_size"]),
        lstm_layers=int(model_cfg["lstm_layers"]),
        dropout=float(model_cfg["dropout"]),
        pretrained=pretrained,
        freeze_backbone=bool(model_cfg.get("freeze_backbone", True)),
        unfreeze_last_feature_blocks=int(model_cfg.get("unfreeze_last_feature_blocks", 0)),
        freeze_batchnorm_stats=bool(model_cfg.get("freeze_batchnorm_stats", False)),
    )


def describe_trainability(model: MobileNetV3SmallLSTM) -> dict:
    batchnorms = [
        module for module in model.backbone.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    affine_trainable = sum(
        parameter.numel()
        for module in batchnorms
        for parameter in module.parameters(recurse=False)
        if parameter.requires_grad
    )
    return {
        "mode": (
            "partial_finetune"
            if model.unfreeze_last_feature_blocks
            else ("frozen_backbone" if model.freeze_backbone else "full_backbone_finetune")
        ),
        "feature_module_count": len(model.backbone),
        "trainable_feature_indices": list(model.trainable_feature_indices),
        "unfreeze_last_feature_blocks": model.unfreeze_last_feature_blocks,
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameter_count": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "backbone_trainable_parameter_count": sum(p.numel() for p in model.backbone.parameters() if p.requires_grad),
        "backbone_frozen_parameter_count": sum(p.numel() for p in model.backbone.parameters() if not p.requires_grad),
        "batchnorm_layer_count": len(batchnorms),
        "batchnorm_running_statistics": "eval_frozen",
        "batchnorm_affine_trainable_parameter_count": affine_trainable,
    }

def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    augmentation_metadata = validate_photometric_augmentation(config)
    spatial_resize_metadata = validate_spatial_resize(config)
    device = choose_device(config["training"]["device"])
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode the HandS fps=30 timeline")
    train_examples = load_split_examples(config, "train")
    validation_examples = load_split_examples(config, "validation")
    loss_fn, loss_metadata = build_loss_function(config, train_examples, device)
    train_files = validate_input_files(config, "train")
    validation_files = validate_input_files(config, "validation")
    for label, configured_path in (
        ("output", config["runtime"]["output_dir"]),
        ("frame cache", config["cache"]["directory"]),
    ):
        target = resolve_path(configured_path)
        probe = target if target.exists() else target.parent
        if not probe.is_dir() or not os.access(probe, os.W_OK | os.X_OK):
            raise PermissionError(f"{label} location is unavailable/not writable: {probe}")
    weight_path = checkpoint_weight_path()
    weight_cached = weight_path.is_file()
    preflight_model = build_model_from_config(config, pretrained=False)
    preflight_optimizer, preflight_optimizer_groups = build_optimizer(preflight_model, config["training"])
    preflight_trainability = describe_trainability(preflight_model)
    if args.preflight:
        info = {
            "status": "ok",
            "train_videos": train_files["videos"],
            "train_segments": len(train_examples),
            "validation_videos": validation_files["videos"],
            "validation_segments": len(validation_examples),
            "gesture_classes": 14,
            "loss": loss_metadata,
            "augmentation": augmentation_metadata,
            "spatial_resize": spatial_resize_metadata,
            "fine_tuning": preflight_trainability,
            "optimizer_parameter_groups": preflight_optimizer_groups,
            "device": str(device),
            "mps_available": torch.backends.mps.is_available(),
            "ffmpeg_available": True,
            "pretrained_weights_cached": weight_cached,
            "pretrained_weights_path": str(weight_path),
            "note": None if weight_cached else "Weights are not cached; full training will ask torchvision to download the official MobileNetV3-Small checkpoint.",
        }
        print("TRAIN_PREFLIGHT=" + json.dumps(info, ensure_ascii=False))
        return 0

    smoke = bool(args.smoke)
    if smoke:
        train_examples = select_smoke_examples(train_examples, config, "train")
        validation_examples = select_smoke_examples(validation_examples, config, "validation")
    logger = configure_logging()
    logger.info("Starting %s; device=%s; train=%d; validation=%d", "smoke" if smoke else "full training", device, len(train_examples), len(validation_examples))
    seed_everything(int(config["training"]["seed"]))
    use_pretrained = bool(config["model"]["pretrained"])
    if smoke:
        use_pretrained = bool(config["smoke"].get("pretrained", False))
    if use_pretrained and not weight_cached:
        logger.warning("MobileNetV3-Small pretrained checkpoint is not cached; torchvision may download it on first model construction.")

    run_dir = create_run_dir(config, args.run_name, smoke=smoke)
    logger = configure_logging(run_dir / "train.log")
    logger.info("Train loss/accuracy/Macro F1 are online training metrics (computed during optimizer updates with train-mode dropout).")
    logger.info("Photometric augmentation: %s", json.dumps(augmentation_metadata, sort_keys=True))
    logger.info("Spatial resize: %s", json.dumps(spatial_resize_metadata, sort_keys=True))
    class_names = load_class_names(config["data"]["classes_file"])
    if loss_metadata["weighted"]:
        logger.info("Weighted CrossEntropy class weights (CE target index is class ID minus one):")
        for item, class_name in zip(loss_metadata["class_table"], class_names):
            logger.info("class_id=%02d | CE_index=%02d | %-34s | train_count=%4d | weight=%.8f",
                        item["class_id"], item["cross_entropy_index"], class_name,
                        item["train_count"], item["weight"])
    shutil.copy2(args.config, run_dir / "config.toml")
    training_cfg = config["training"]
    model = build_model_from_config(config, pretrained=use_pretrained).to(device)
    optimizer, optimizer_parameter_groups = build_optimizer(model, training_cfg)
    finetuning_metadata = describe_trainability(model)
    logger.info("Fine-tuning metadata: %s", json.dumps(finetuning_metadata, sort_keys=True))
    for group in optimizer_parameter_groups:
        logger.info("Optimizer group %s: lr=%g weight_decay=%g trainable_parameters=%d tensors=%d",
                    group["name"], group["learning_rate"], group["weight_decay"],
                    group["trainable_parameter_count"], group["parameter_tensor_count"])
    train_dataset = HandSSequenceDataset(
        train_examples, config, logger, smoke=smoke, training=True
    )
    validation_dataset = HandSSequenceDataset(
        validation_examples, config, logger, smoke=smoke, training=False
    )
    train_sampler = VideoGroupedSampler(train_dataset, int(training_cfg["seed"]))
    batch_size = int(training_cfg["batch_size"])
    workers = int(training_cfg["num_workers"])
    if augmentation_metadata["enabled"]:
        train_generator = torch.Generator().manual_seed(int(training_cfg["seed"]))
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=workers,
            pin_memory=False, worker_init_fn=seed_worker, generator=train_generator,
        )
    else:
        # Preserve the pre-augmentation DataLoader path for older experiment configs.
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler,
            num_workers=workers, pin_memory=False,
        )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=False,
    )
    epochs = int(args.epochs or (config["smoke"]["epochs"] if smoke else training_cfg["epochs"]))
    best_macro_f1 = -1.0
    history_path = run_dir / "history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "epoch", "train_loss", "train_accuracy", "train_macro_f1", "train_data_preprocessing_seconds", "train_device_transfer_seconds", "train_model_compute_seconds",
            "validation_loss", "validation_accuracy", "validation_macro_f1", "validation_data_preprocessing_seconds", "validation_device_transfer_seconds", "validation_model_inference_seconds",
        ])
        writer.writeheader()
        for epoch in range(epochs):
            train_sampler.set_epoch(epoch)
            train_stats = _epoch(model, train_loader, loss_fn, device, optimizer, float(training_cfg["gradient_clip_norm"]))
            val_stats = _epoch(model, validation_loader, loss_fn, device)
            from sklearn.metrics import accuracy_score, f1_score
            train_acc = float(accuracy_score(train_stats["truth"], train_stats["predictions"]))
            train_f1 = float(f1_score(train_stats["truth"], train_stats["predictions"], labels=list(range(14)), average="macro", zero_division=0))
            val_acc = float(accuracy_score(val_stats["truth"], val_stats["predictions"]))
            val_f1 = float(f1_score(val_stats["truth"], val_stats["predictions"], labels=list(range(14)), average="macro", zero_division=0))
            row = {
                "epoch": epoch + 1,
                "train_loss": train_stats["loss"], "train_accuracy": train_acc, "train_macro_f1": train_f1,
                "train_data_preprocessing_seconds": train_stats["data_preprocessing_seconds"],
                "train_device_transfer_seconds": train_stats["device_transfer_seconds"],
                "train_model_compute_seconds": train_stats["model_compute_seconds"],
                "validation_loss": val_stats["loss"], "validation_accuracy": val_acc, "validation_macro_f1": val_f1,
                "validation_data_preprocessing_seconds": val_stats["data_preprocessing_seconds"],
                "validation_device_transfer_seconds": val_stats["device_transfer_seconds"],
                "validation_model_inference_seconds": val_stats["model_compute_seconds"],
            }
            writer.writerow(row)
            stream.flush()
            logger.info("Epoch %d/%d train loss %.4f acc %.4f macro-F1 %.4f | val loss %.4f acc %.4f macro-F1 %.4f | prep %.2fs/%.2fs model %.2fs/%.2fs",
                        epoch + 1, epochs, train_stats["loss"], train_acc, train_f1, val_stats["loss"], val_acc, val_f1,
                        train_stats["data_preprocessing_seconds"], val_stats["data_preprocessing_seconds"],
                        train_stats["model_compute_seconds"], val_stats["model_compute_seconds"])
            if val_f1 > best_macro_f1:
                best_macro_f1 = val_f1
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch + 1,
                    "validation_macro_f1": val_f1,
                    "class_ids": list(range(1, 15)),
                    "run_id": run_dir.name,
                    "smoke": smoke,
                    "training_video_ids": sorted({item["video_id"] for item in train_examples}),
                    "environment": environment_info(device),
                    "pretrained_backbone_used": use_pretrained,
                    "loss": loss_metadata,
                    "train_metrics_semantics": "online_training_metrics",
                    "augmentation": augmentation_metadata,
                    "spatial_resize": spatial_resize_metadata,
                    "fine_tuning": finetuning_metadata,
                    "optimizer_parameter_groups": optimizer_parameter_groups,
                }, run_dir / "best_checkpoint.pt")
                report_dir = run_dir / "best_validation"
                write_validation_artifacts(report_dir, val_stats["truth"], val_stats["predictions"], class_names)
                write_predictions(report_dir / "predictions.csv", validation_examples, val_stats["predictions"])
    meta = {
        "run_id": run_dir.name,
        "smoke": smoke,
        "train_segments": len(train_examples),
        "validation_segments": len(validation_examples),
        "feature_shape": [int(config["preprocessing"]["sample_count"]), 3, int(config["preprocessing"]["height"]), int(config["preprocessing"]["width"])],
        "best_validation_macro_f1": best_macro_f1,
        "pretrained_backbone_used": use_pretrained,
        "loss": loss_metadata,
        "train_metrics_semantics": "online_training_metrics",
        "augmentation": augmentation_metadata,
        "spatial_resize": spatial_resize_metadata,
        "fine_tuning": finetuning_metadata,
        "optimizer_parameter_groups": optimizer_parameter_groups,
        "device": str(device),
        "environment": environment_info(device),
        "official_test_loaded": False,
    }
    write_json(run_dir / "run_metadata.json", meta)
    logger.info("Best checkpoint: %s", run_dir / "best_checkpoint.pt")
    print(f"RUN_DIR={run_dir}")
    print(f"BEST_CHECKPOINT={run_dir / 'best_checkpoint.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
