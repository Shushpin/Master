"""Rebuild local experiment metadata from author-supplied HandS annotations.

No video decoding, landmark coordinate loading, fitting or inference is performed.
The recorded timeline counts are historical audit metadata, not a new decode check.
Existing local audit files are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ipnhands import build_manifest_row, read_annotation_file, read_frame_counts, read_split


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible_projection(rows: list[dict], assignments: dict[str, dict]) -> list[list]:
    return sorted([
        row["video_id"], int(row["segment_index"]), int(row["class_id"]),
        int(row["start_frame"]), int(row["end_frame"]),
        assignments[row["video_id"]]["proposed_train_val_test"],
    ] for row in rows if int(row["class_id"]) in range(1, 15)
        and row["segment_validation_status"] == "ok")


def build_metadata(root: Path, protocol: Path) -> tuple[list[dict], bytes, dict]:
    contract = json.loads((protocol / "dataset_contract.json").read_text())
    split_path = protocol / "train_validation_split.csv"
    timeline_path = protocol / "video_timeline_counts.csv"
    for path, key in [(split_path, "split_sha256"), (timeline_path, "timeline_sha256")]:
        if sha256(path) != contract[key]:
            raise ValueError(f"Protocol checksum mismatch: {path.name}")
    for relative, expected in contract["source_metadata_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to((root / "data/annotations").resolve()):
            raise ValueError("Contract path is outside data/annotations")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing/different HandS metadata: {relative}; do not change the frozen protocol to bypass this check")
    split_rows = read_csv(split_path)
    assignments = {r["video_id"]: r for r in split_rows}
    if len(assignments) != len(split_rows):
        raise ValueError("Duplicate video ID in split registry")
    timeline_rows = read_csv(timeline_path)
    timelines = {r["video_id"]: r for r in timeline_rows}
    if len(timelines) != len(timeline_rows) or set(timelines) != set(assignments):
        raise ValueError("Timeline and split video IDs differ or contain duplicates")
    annotation_root = root / "data/annotations"
    train_ids = read_split(annotation_root / "splits/train_list.txt")
    test_ids = read_split(annotation_root / "splits/test_list.txt")
    if (len(train_ids) != len(set(train_ids)) or len(test_ids) != len(set(test_ids))
            or set(train_ids) & set(test_ids)
            or set(train_ids) | set(test_ids) != set(assignments)):
        raise ValueError("Official split overlap, duplicate or coverage mismatch")
    frame_counts = read_frame_counts(annotation_root / "frame_counts.csv")
    classes = {int(r["id"]): r for r in read_csv(annotation_root / "classes.txt")}
    if set(classes) != set(range(15)):
        raise ValueError("Expected NOG=0 and gesture classes 1..14")
    rows = []
    for video_id, assignment in sorted(assignments.items()):
        if not re.fullmatch(r"[A-Za-z0-9_#-]+", video_id):
            raise ValueError("Unsafe or unsupported video identifier")
        official = "train" if video_id in set(train_ids) else "test"
        fold = assignment["proposed_train_val_test"]
        if (assignment["official_split"] != official or
            (fold == "test") != (official == "test") or
            fold not in {"train", "validation", "test"}):
            raise ValueError(f"Official/fold split mismatch: {video_id}")
        video = Path("data/raw/videos/videos") / f"{video_id}.avi"
        landmarks = Path("data/landmarks/mp_hands/landmarks_mp_hands") / f"{video_id}.json"
        annotation = Path("data/annotations/temporal_annotations") / f"{video_id}.txt"
        for relative in [video, landmarks, annotation]:
            if not (root / relative).is_file():
                raise FileNotFoundError(f"Place the author-supplied file at {relative}")
        expected = int(timelines[video_id]["frames_ipnhands_expected"])
        observed = int(timelines[video_id]["video_frames_decoded"])
        if frame_counts[video_id]["frames_ipnhands"] != expected:
            raise ValueError(f"Frame-count metadata differs: {video_id}")
        for index, segment in enumerate(read_annotation_file(root / annotation)):
            info = classes[segment.class_id]
            row = build_manifest_row(
                video_id=video_id, video_path=video.as_posix(),
                annotation_path=annotation.as_posix(), landmarks_path=landmarks.as_posix(),
                split=official, class_id=segment.class_id, class_code=info["code"],
                class_name=info["gesture"], segment_index=index,
                start_frame=segment.start_frame, end_frame=segment.end_frame,
                frames_ipnhands_expected=expected, video_frames_decoded=observed,
                landmarks_frame_count=0, video_issue="historical_timeline_count_not_redecoded",
                landmarks_issue="file_present_coordinates_not_revalidated",
            )
            # Use the historical fps=30 status vocabulary rather than raw-frame wording.
            row["segment_validation_status"] = row["segment_validation_status"].replace(
                "extends_past_fully_decoded_video", "extends_past_fps30_filtered_timeline")
            row["recording_group_prefix_proxy"] = assignment["group_prefix_proxy"]
            rows.append(row)
    projection = eligible_projection(rows, assignments)
    digest = hashlib.sha256(json.dumps(projection, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if digest != contract["eligible_projection_sha256"]:
        raise ValueError("Eligible segments differ from the frozen study")
    counts = {}
    for fold, expected in contract["expected_counts"].items():
        selected = [r for r in projection if r[-1] == fold]
        counts[fold] = {"videos": len({r[0] for r in selected}), "segments": len(selected)}
        if counts[fold] != expected:
            raise ValueError(f"Fold counts differ: {fold}")
    return rows, split_path.read_bytes(), counts


def write_metadata(root: Path, rows: list[dict], split_bytes: bytes) -> None:
    out = root / "results/audit"
    targets = [out / "dataset_manifest.csv", out / "train_validation_split.csv"]
    if any(path.exists() for path in targets):
        raise FileExistsError("Existing audit files are preserved; use --check-only instead")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    out.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental overwrites, including concurrent runs.
    with targets[0].open("xb") as stream:
        stream.write(buffer.getvalue().encode("utf-8-sig"))
    with targets[1].open("xb") as stream:
        stream.write(split_bytes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify source metadata and protocol without writing files")
    args = parser.parse_args()
    rows, split_bytes, counts = build_metadata(ROOT, ROOT / "protocol")
    if not args.check_only:
        write_metadata(ROOT, rows, split_bytes)
    print(json.dumps({"status": "ok", "check_only": args.check_only,
                      "counts": counts, "frames_decoded": False,
                      "landmark_coordinates_loaded": False, "inference_run": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
