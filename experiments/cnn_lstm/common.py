from __future__ import annotations

import csv
import json
import logging
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from experiments.cnn_lstm.dataset import ROOT, resolve_path


def configure_logging(path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("cnn_lstm")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    if path is not None:
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = int(torch.initial_seed() % (2**32))
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def choose_device(value: str) -> torch.device:
    if value == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if value == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return torch.device("mps")
    if value == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unsupported device setting: {value}")


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def environment_info(device: torch.device) -> dict[str, Any]:
    try:
        import torchvision
        torchvision_version = torchvision.__version__
    except Exception as exc:  # pragma: no cover - environment diagnostic
        torchvision_version = f"unavailable: {exc}"
    return {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision_version,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def load_class_names(path: str | Path) -> list[str]:
    with resolve_path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        mapping = {int(row["id"]): row["gesture"] for row in rows}
    return [mapping[i] for i in range(1, 15)]


def metrics_payload(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict[str, Any]:
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "sample_count": len(y_true),
    }


def write_validation_artifacts(output_dir: Path, y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = metrics_payload(y_true, y_pred, class_names)
    report = payload["classification_report"]
    payload["classification_report_text"] = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0,
    )
    (output_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "classification_report.txt").write_text(payload["classification_report_text"], encoding="utf-8")
    (output_dir / "classification_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    matrix = np.asarray(payload["confusion_matrix"], dtype=np.int64)
    with (output_dir / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/pred", *class_names])
        for name, row in zip(class_names, matrix.tolist()):
            writer.writerow([name, *row])
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set(title="CNN + LSTM confusion matrix", xlabel="Predicted class", ylabel="True class")
    ax.set_xticks(range(len(class_names)), class_names, rotation=90)
    ax.set_yticks(range(len(class_names)), class_names)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return payload


def create_run_dir(config: dict[str, Any], run_name: str | None, smoke: bool = False) -> Path:
    root = resolve_path(config["runtime"]["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = run_name or ("smoke" if smoke else "train")
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in name)
    path = root / f"{stamp}_{safe}"
    path.mkdir(parents=False, exist_ok=False)
    return path


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def checkpoint_weight_path() -> Path:
    from torchvision.models import MobileNet_V3_Small_Weights
    return Path(torch.hub.get_dir()) / "checkpoints" / MobileNet_V3_Small_Weights.DEFAULT.url.rsplit("/", 1)[1]


def write_predictions(path: Path, examples: list[dict[str, Any]], predictions: list[int]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_id", "segment_index", "predicted_class_id"])
        for example, prediction in zip(examples, predictions):
            writer.writerow([example["video_id"], example["segment_index"], prediction + 1])
