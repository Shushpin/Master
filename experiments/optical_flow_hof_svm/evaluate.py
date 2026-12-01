from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.optical_flow_hof_svm.experiment import (  # noqa: E402
    acquire_official_test_lock,
    class_name_map,
    configure_logging,
    create_run_dir,
    environment_info,
    extract_dataset,
    load_config,
    load_examples,
    load_saved_extraction_config,
    peak_rss_bytes,
    prediction_timing,
    save_metrics,
    select_smoke_examples,
    validate_verified_fold_counts,
    validate_evaluation_preflight,
    write_predictions,
    write_video_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved Farneback + HOF + SVM model.")
    parser.add_argument("--model", required=True, help="Path to model.joblib produced by train.py")
    parser.add_argument("--config", default=str(HERE / "config.toml"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--smoke", action="store_true", help="Evaluate a tiny validation subset only.")
    parser.add_argument("--confirm-official-test", action="store_true", help="Required to access official test, once per model.")
    parser.add_argument("--preflight", action="store_true", help="Validate config/model/files without reading examples, extracting features, inference, or acquiring a lock.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    current_config = load_config(args.config)
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    artifact = joblib.load(model_path)
    if args.split == "test" and artifact.get("smoke_test"):
        raise SystemExit("A smoke-test model cannot be evaluated on official test.")
    config = load_saved_extraction_config(current_config, artifact)
    preflight = validate_evaluation_preflight(config, artifact, model_path, args.split)
    if args.preflight:
        lock_path = model_path.parent / "official_test_evaluation_started.lock"
        lock_status = "present (official-test run remains blocked until stale lock is archived)" if lock_path.exists() else "not present"
        print(f"PREFLIGHT_OK={json.dumps(preflight, sort_keys=True)}")
        print(f"OFFICIAL_TEST_LOCK={lock_status}")
        print(
            "NO_TEST_EXAMPLES_LOADED=1; TEST_VIDEO_IDS_AND_PATHS_CHECKED="
            f"{preflight['test_video_files_checked']}; NO_FEATURES_EXTRACTED=1; "
            "NO_INFERENCE=1; NO_LOCK_CREATED=1"
        )
        return 0
    if args.split == "test":
        if args.smoke:
            raise SystemExit("Smoke evaluation is restricted to validation.")
        if not args.confirm_official_test:
            raise SystemExit("Official test access requires --confirm-official-test.")

    # All configuration, runtime, file, and model checks have passed before lock creation.
    test_lock = None
    if args.split == "test":
        test_lock = acquire_official_test_lock(model_path, artifact.get("run_id"))

    logger = configure_logging()
    examples = load_examples(config, args.split)
    if args.split != "test":
        validate_verified_fold_counts(config, "validation", examples)
    else:
        validate_verified_fold_counts(config, "test", examples)
    if args.smoke:
        if args.split != "validation":
            raise SystemExit("Smoke evaluation cannot access official test.")
        smoke = config["smoke_test"]
        smoke_classes = sorted(map(int, smoke["class_ids"]))
        examples = select_smoke_examples(
            [row for row in examples if row["class_id"] in smoke_classes],
            int(smoke["validation_segments_per_class"]),
            int(smoke["seed"]) + 1,
            smoke_classes,
        )
        logger.info("Validation smoke subset: %d segments, classes=%s", len(examples), smoke_classes)

    train_video_ids = set(artifact.get("training_video_ids", []))
    eval_video_ids = {row["video_id"] for row in examples}
    overlap = train_video_ids & eval_video_ids
    if overlap:
        raise RuntimeError(f"leakage guard failed: evaluation overlaps training videos: {sorted(overlap)[:10]}")
    if args.split == "test" and any(row["official_split"] != "test" for row in examples):
        raise RuntimeError("official test evaluation contains a non-test example")

    run_dir = create_run_dir(
        config,
        name=f"evaluation_{args.split}_{datetime.now().strftime('%H%M%S')}",
        smoke=args.smoke,
    )
    logger = configure_logging(run_dir / "evaluate.log")
    logger.info(
        "Evaluation split=%s; smoke=%s; examples=%d; model run=%s",
        args.split, args.smoke, len(examples), artifact.get("run_id"),
    )
    if test_lock:
        logger.warning("Official test evaluation lock: %s", test_lock)

    rss_before = peak_rss_bytes()
    X, y_true, metadata, extraction_timing, diagnostics = extract_dataset(examples, config, logger)
    predict_started = time.perf_counter()
    y_pred = artifact["pipeline"].predict(X)
    predict_wall = time.perf_counter() - predict_started
    timing = {
        "feature_extraction": extraction_timing,
        "svm_prediction": prediction_timing(artifact["pipeline"], X),
        "svm_prediction_wall_seconds": predict_wall,
        "measured_preprocessing_plus_classification_seconds": extraction_timing["feature_extraction_wall_seconds"] + predict_wall,
        "end_to_end_scope": (
            "video decode + grayscale/resize + Farneback/HOF + classification"
            if extraction_timing["cache_miss_videos"] == extraction_timing["video_count"]
            else "cached HOF feature load + classification; not full video-pipeline FPS"
        ),
        "peak_rss_before_bytes": rss_before,
        "peak_rss_after_bytes": peak_rss_bytes(),
    }
    result_dir = run_dir / args.split
    result_dir.mkdir()
    class_names = class_name_map((ROOT / config["data"]["classes_file"]).resolve())
    metrics = save_metrics(result_dir, y_true, y_pred, artifact["class_ids"], class_names, timing)
    write_predictions(result_dir / "predictions.csv", metadata, y_true, y_pred)
    write_video_diagnostics(run_dir / "video_diagnostics.csv", diagnostics)
    evaluation_meta = {
        "model": str(model_path),
        "training_run_id": artifact.get("run_id"),
        "evaluation_split": args.split,
        "smoke_subset": bool(args.smoke),
        "sample_count": len(y_true),
        "video_count": len(eval_video_ids),
        "class_ids": artifact["class_ids"],
        "feature_fingerprint": artifact["feature_fingerprint"],
        "official_test_access_confirmed": bool(args.confirm_official_test and args.split == "test"),
        "metrics": {key: metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")},
        "timing": timing,
        "environment": environment_info(),
    }
    (run_dir / "evaluation_metadata.json").write_text(json.dumps(evaluation_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if test_lock:
        (model_path.parent / "official_test_evaluation_completed.json").write_text(
            json.dumps({"evaluation_dir": str(run_dir), "completed_at": datetime.now().isoformat()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    logger.info("%s macro-F1 %.4f; accuracy %.4f", args.split, metrics["macro_f1"], metrics["accuracy"])
    logger.info("Evaluation artifacts: %s", run_dir)
    print(f"EVALUATION_DIR={run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
