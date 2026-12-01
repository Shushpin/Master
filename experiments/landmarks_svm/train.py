from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.landmarks_svm.experiment import (  # noqa: E402
    class_name_map,
    configure_logging,
    create_run_dir,
    environment_info,
    extract_dataset,
    load_config,
    load_examples,
    model_prediction_timing,
    read_csv,
    save_metrics,
    select_smoke_examples,
    write_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the IPN HandS landmarks + temporal features + SVM model.")
    parser.add_argument("--config", default=str(HERE / "config.toml"))
    parser.add_argument("--smoke", action="store_true", help="Use a tiny stratified train/validation subset; never reads official test.")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    run_dir = create_run_dir(config, args.run_name, smoke=args.smoke)
    logger = configure_logging(run_dir / "train.log")
    logger.info("Run directory: %s", run_dir)
    logger.info("Smoke mode: %s; official test examples are not extracted or evaluated by train.py", args.smoke)

    train_examples = load_examples(config, "train")
    validation_examples = load_examples(config, "validation")
    train_videos = {row["video_id"] for row in train_examples}
    validation_videos = {row["video_id"] for row in validation_examples}
    if train_videos & validation_videos:
        raise RuntimeError("Leakage guard failed: train and validation video IDs overlap")
    split_rows = read_csv((ROOT / config["data"]["split_file"]).resolve())
    train_groups = {row["group_prefix_proxy"] for row in split_rows if row["proposed_train_val_test"] == "train"}
    validation_groups = {row["group_prefix_proxy"] for row in split_rows if row["proposed_train_val_test"] == "validation"}
    if train_groups & validation_groups:
        raise RuntimeError("Leakage guard failed: filename-prefix groups overlap between train and validation")
    if not train_examples or not validation_examples:
        raise RuntimeError("Train and validation sets must both contain examples")

    if args.smoke:
        smoke = config["smoke_test"]
        train_examples = select_smoke_examples(train_examples, int(smoke["train_segments_per_class"]), int(smoke["seed"]))
        validation_examples = select_smoke_examples(validation_examples, int(smoke["validation_segments_per_class"]), int(smoke["seed"]) + 1)
        logger.info("Smoke subset: %d train segments, %d validation segments", len(train_examples), len(validation_examples))

    X_train, y_train, train_meta, train_extract_seconds = extract_dataset(train_examples, config, logger)
    X_val, y_val, val_meta, val_extract_seconds = extract_dataset(validation_examples, config, logger)
    class_ids = sorted(map(int, config["data"]["gesture_class_ids"]))
    if set(np.unique(y_train)) != set(class_ids):
        raise RuntimeError(f"Training examples must contain all configured classes; got {sorted(np.unique(y_train))}")
    if set(np.unique(y_val)) != set(class_ids):
        raise RuntimeError(f"Validation examples must contain all configured classes; got {sorted(np.unique(y_val))}")
    if X_train.shape[1] != X_val.shape[1]:
        raise RuntimeError("Train/validation feature dimensions differ")

    svm_cfg = config["svm"]
    steps = []
    if svm_cfg["standardize"]:
        steps.append(("scaler", StandardScaler()))
    class_weight = svm_cfg["class_weight"]
    if isinstance(class_weight, str) and class_weight.lower() in {"none", "null", ""}:
        class_weight = None
    steps.append(("svm", SVC(
        kernel=svm_cfg["kernel"],
        C=float(svm_cfg["C"]),
        gamma=svm_cfg["gamma"],
        class_weight=class_weight,
        cache_size=float(svm_cfg["cache_size_mb"]),
        random_state=int(svm_cfg["random_seed"]),
        decision_function_shape="ovr",
    )))
    model = Pipeline(steps)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    logger.info("SVM fit complete: %.2f s", fit_seconds)

    validation_dir = run_dir / "validation"
    validation_dir.mkdir()
    y_pred = model.predict(X_val)
    timing = model_prediction_timing(model, X_val)
    timing.update({
        "train_feature_extraction_seconds": train_extract_seconds,
        "validation_feature_extraction_seconds": val_extract_seconds,
        "svm_fit_seconds": fit_seconds,
    })
    names = class_name_map((ROOT / config["data"]["classes_file"]).resolve())
    metrics = save_metrics(validation_dir, y_val, y_pred, class_ids, names, timing)
    write_predictions(validation_dir / "predictions.csv", val_meta, y_val, y_pred)

    artifact = {
        "pipeline": model,
        "class_ids": class_ids,
        "feature_config": config["features"],
        "smoke_test": bool(args.smoke),
        "run_id": run_dir.name,
        "training_video_ids": sorted({row["video_id"] for row in train_meta}),
    }
    model_path = run_dir / "model.joblib"
    joblib.dump(artifact, model_path, compress=3)
    shutil.copy2(args.config, run_dir / "config.toml")
    metadata = {
        "run_id": run_dir.name,
        "smoke_test": bool(args.smoke),
        "train_segments": len(train_meta),
        "validation_segments": len(val_meta),
        "train_video_ids": sorted({row["video_id"] for row in train_meta}),
        "validation_video_ids": sorted({row["video_id"] for row in val_meta}),
        "official_test_examples_extracted_or_evaluated": False,
        "class_ids": class_ids,
        "feature_dimension": int(X_train.shape[1]),
        "model_size_bytes": model_path.stat().st_size,
        "validation_metrics": {key: metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
        "timing": timing,
        "environment": environment_info(),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Validation macro-F1: %.4f; accuracy: %.4f", metrics["macro_f1"], metrics["accuracy"])
    logger.info("Model saved: %s", model_path)
    print(f"RUN_DIR={run_dir}")
    print(f"MODEL={model_path}")
    print(f"VALIDATION_METRICS={validation_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
