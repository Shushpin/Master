from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.landmarks_svm.experiment import (  # noqa: E402
    class_name_map,
    configure_logging,
    extract_dataset,
    load_config,
    load_examples,
    model_prediction_timing,
    save_metrics,
    select_smoke_examples,
    write_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved landmarks + SVM model.")
    parser.add_argument("--model", required=True, help="Path to model.joblib produced by train.py")
    parser.add_argument("--config", default=str(HERE / "config.toml"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--smoke", action="store_true", help="Evaluate a tiny validation subset only.")
    parser.add_argument("--confirm-official-test", action="store_true", help="Required to access the official test split.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    artifact = joblib.load(model_path)
    if args.split == "test":
        if args.smoke:
            raise SystemExit("Smoke mode cannot access the official test split.")
        if not args.confirm_official_test:
            raise SystemExit("Official test access is locked. Add --confirm-official-test only for final evaluation.")
        if artifact.get("smoke_test"):
            raise SystemExit("A smoke-test model cannot be evaluated on the official test split.")

    logger = configure_logging()
    examples = load_examples(config, args.split)
    if args.smoke:
        if args.split != "validation":
            raise SystemExit("Evaluation smoke mode is restricted to validation.")
        smoke = config["smoke_test"]
        examples = select_smoke_examples(
            examples,
            int(smoke["validation_segments_per_class"]),
            int(smoke["seed"]) + 1,
        )
        logger.info("Smoke evaluation subset: %d validation segments", len(examples))
    training_videos = set(artifact.get("training_video_ids", []))
    # Metadata is also stored next to the artifact; use it as the source of
    # training IDs because the compact serialized model remains portable.
    metadata_path = model_path.parent / "run_metadata.json"
    if metadata_path.exists():
        run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        training_videos = set(run_metadata.get("train_video_ids", []))
    evaluation_videos = {row["video_id"] for row in examples}
    if training_videos & evaluation_videos:
        raise RuntimeError("Leakage guard failed: evaluation includes a training video")
    if args.split == "test" and any(row["official_split"] != "test" for row in examples):
        raise RuntimeError("Official test evaluation includes a non-test video")

    eval_dir = model_path.parent / "evaluations" / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.split}"
    eval_dir.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(eval_dir / "evaluate.log")
    logger.info("Split=%s; smoke=%s; segments=%d", args.split, args.smoke, len(examples))
    feature_config = artifact["feature_config"]
    eval_config = {**config, "features": feature_config}
    X, y_true, metadata, feature_seconds = extract_dataset(examples, eval_config, logger)
    model = artifact["pipeline"]
    y_pred = model.predict(X)
    timing = model_prediction_timing(model, X)
    timing["feature_extraction_seconds"] = feature_seconds
    timing["split"] = args.split
    timing["official_test_access_confirmed"] = bool(args.confirm_official_test and args.split == "test")
    names = class_name_map((ROOT / config["data"]["classes_file"]).resolve())

    metrics = save_metrics(eval_dir, y_true, y_pred, artifact["class_ids"], names, timing)
    write_predictions(eval_dir / "predictions.csv", metadata, y_true, y_pred)
    output_metadata = {
        "model": str(model_path),
        "training_run_id": artifact.get("run_id"),
        "evaluation_split": args.split,
        "sample_count": len(y_true),
        "video_count": len(evaluation_videos),
        "official_test_access_confirmed": timing["official_test_access_confirmed"],
        "smoke_subset": bool(args.smoke),
        "metrics": {key: metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
    }
    (eval_dir / "evaluation_metadata.json").write_text(json.dumps(output_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("%s macro-F1: %.4f; accuracy: %.4f", args.split, metrics["macro_f1"], metrics["accuracy"])
    logger.info("Evaluation outputs: %s", eval_dir)
    print(f"EVALUATION_DIR={eval_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
