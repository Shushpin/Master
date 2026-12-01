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

from experiments.optical_flow_hof_svm.experiment import (  # noqa: E402
    assert_no_split_leakage,
    class_name_map,
    configure_logging,
    create_run_dir,
    environment_info,
    extract_dataset,
    feature_fingerprint,
    load_config,
    load_examples,
    peak_rss_bytes,
    prediction_timing,
    save_metrics,
    select_smoke_examples,
    validate_verified_fold_counts,
    write_predictions,
    write_video_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Farneback Optical Flow + HOF + SVM on IPN HandS.")
    parser.add_argument("--config", default=str(HERE / "config.toml"))
    parser.add_argument("--smoke", action="store_true", help="Run a tiny train/validation smoke only; test is never read.")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    assert_no_split_leakage(config)
    run_dir = create_run_dir(config, args.run_name, smoke=args.smoke)
    logger = configure_logging(run_dir / "train.log")
    logger.info("Run directory: %s", run_dir)
    logger.info("Smoke=%s; training script never extracts or evaluates official test examples", args.smoke)

    train_all = load_examples(config, "train")
    validation_all = load_examples(config, "validation")
    validate_verified_fold_counts(config, "train", train_all)
    validate_verified_fold_counts(config, "validation", validation_all)
    logger.info(
        "Verified input counts: train %d segments / %d videos; validation %d / %d videos",
        len(train_all), len({x["video_id"] for x in train_all}),
        len(validation_all), len({x["video_id"] for x in validation_all}),
    )

    class_ids = sorted(map(int, config["data"]["gesture_class_ids"]))
    train_examples, validation_examples = train_all, validation_all
    if args.smoke:
        smoke_cfg = config["smoke_test"]
        class_ids = sorted(map(int, smoke_cfg["class_ids"]))
        train_candidates = [row for row in train_all if row["class_id"] in class_ids]
        validation_candidates = [row for row in validation_all if row["class_id"] in class_ids]
        train_examples = select_smoke_examples(
            train_candidates, int(smoke_cfg["train_segments_per_class"]),
            int(smoke_cfg["seed"]), class_ids,
        )
        validation_examples = select_smoke_examples(
            validation_candidates, int(smoke_cfg["validation_segments_per_class"]),
            int(smoke_cfg["seed"]) + 1, class_ids,
        )
        logger.info(
            "Smoke subset: classes=%s, train=%d segments/%d videos, validation=%d/%d videos",
            class_ids, len(train_examples), len({x["video_id"] for x in train_examples}),
            len(validation_examples), len({x["video_id"] for x in validation_examples}),
        )

    train_videos = {row["video_id"] for row in train_examples}
    validation_videos = {row["video_id"] for row in validation_examples}
    if train_videos & validation_videos:
        raise RuntimeError("Leakage guard failed: a video appears in train and validation")

    peak_rss_before = peak_rss_bytes()
    X_train, y_train, train_meta, train_timing, train_diagnostics = extract_dataset(train_examples, config, logger)
    X_val, y_val, val_meta, val_timing, val_diagnostics = extract_dataset(validation_examples, config, logger)
    if set(np.unique(y_train)) != set(class_ids) or set(np.unique(y_val)) != set(class_ids):
        raise RuntimeError("Every training and validation class must have at least one sample")
    if X_train.shape[1] != X_val.shape[1]:
        raise RuntimeError("Train and validation HOF feature dimensions differ")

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
    fit_started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    logger.info("SVM fit time: %.3f s", fit_seconds)

    validation_dir = run_dir / "validation"
    validation_dir.mkdir()
    predict_started = time.perf_counter()
    y_pred = model.predict(X_val)
    predict_wall_seconds = time.perf_counter() - predict_started
    predict_timing = prediction_timing(model, X_val)
    val_pipeline_seconds = val_timing["feature_extraction_wall_seconds"] + predict_wall_seconds
    val_cache_complete = val_timing["cache_miss_videos"] == val_timing["video_count"]
    timing = {
        "train": train_timing,
        "validation": val_timing,
        "svm_fit_seconds": fit_seconds,
        "svm_validation_predict_wall_seconds": predict_wall_seconds,
        **predict_timing,
        "measured_preprocessing_plus_classification_seconds": val_pipeline_seconds,
        "end_to_end_scope": (
            "video decode + grayscale/resize + Farneback/HOF + classification"
            if val_cache_complete else "cached feature load + classification; not full video-pipeline FPS"
        ),
        "peak_rss_before_bytes": peak_rss_before,
        "peak_rss_after_bytes": peak_rss_bytes(),
    }
    names = class_name_map((ROOT / config["data"]["classes_file"]).resolve())
    metrics = save_metrics(validation_dir, y_val, y_pred, class_ids, names, timing)
    write_predictions(validation_dir / "predictions.csv", val_meta, y_val, y_pred)
    write_video_diagnostics(
        run_dir / "video_diagnostics.csv",
        train_diagnostics + val_diagnostics,
    )

    extraction_config = {
        key: config[key]
        for key in ("preprocessing", "temporal", "farneback", "hof", "cache")
    }
    artifact = {
        "pipeline": model,
        "class_ids": class_ids,
        "extraction_config": extraction_config,
        "feature_fingerprint": feature_fingerprint(config),
        "smoke_test": bool(args.smoke),
        "run_id": run_dir.name,
        "training_video_ids": sorted(train_videos),
    }
    model_path = run_dir / "model.joblib"
    joblib.dump(artifact, model_path, compress=3)
    shutil.copy2(args.config, run_dir / "config.toml")
    metadata = {
        "run_id": run_dir.name,
        "smoke_test": bool(args.smoke),
        "training_segments": len(train_meta),
        "validation_segments": len(val_meta),
        "training_video_ids": sorted(train_videos),
        "validation_video_ids": sorted(validation_videos),
        "official_test_examples_extracted_or_evaluated": False,
        "class_ids": class_ids,
        "feature_dimension": int(X_train.shape[1]),
        "model_size_bytes": model_path.stat().st_size,
        "cache_fingerprint": artifact["feature_fingerprint"],
        "validation_metrics": {key: metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")},
        "timing": timing,
        "environment": environment_info(),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Validation macro-F1 %.4f; accuracy %.4f", metrics["macro_f1"], metrics["accuracy"])
    logger.info("Model saved: %s", model_path)
    print(f"RUN_DIR={run_dir}")
    print(f"MODEL={model_path}")
    print(f"VALIDATION_METRICS={validation_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
