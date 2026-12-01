#!/usr/bin/env python3
"""Full, read-only IPN HandS audit. Writes reports only under results/audit."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ipnhands import build_manifest_row

DATA = ROOT / "data"
VIDEO_DIR = DATA / "raw" / "videos" / "videos"
ANNOTATION_DIR = DATA / "annotations" / "temporal_annotations"
LANDMARK_DIR = DATA / "landmarks" / "mp_hands" / "landmarks_mp_hands"
ANNOTATION_ROOT = DATA / "annotations"
SPLIT_DIR = ANNOTATION_ROOT / "splits"
OUT = ROOT / "results" / "audit"
README_HANDS = ROOT / "reference" / "IPN-hand-master" / "README_HandS.md"
CHUNK = 8 * 1024 * 1024

EXPECTED_SHA256 = {
    "IPN_HandS_annotations.zip": "4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71",
    "IPN_HandS_landmarks_GT.zip": "493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d",
    "IPN_HandS_landmarks_MPHands.zip": "e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598",
    "IPN_HandS_landmarks_MPHolistic.zip": "4746db8afa7376ae647c4c61c58cba963aa22fbc3458edbc06fc88775ab972b8",
}


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def ignored_path(path: Path) -> bool:
    parts = set(path.relative_to(ROOT).parts)
    return bool(parts & {".venv", ".git", "__pycache__", ".pytest_cache", ".mypy_cache"}) or "results/audit" in str(path.relative_to(ROOT)) or path.name == ".DS_Store" or path.name == "CODEX_HANDOFF.zip"


def inventory_and_hashes() -> tuple[dict[str, tuple[str, int]], list[dict], int]:
    started = time.time()
    files = sorted(path for path in ROOT.rglob("*") if path.is_file() and not ignored_path(path))
    hashes: dict[str, tuple[str, int]] = {}
    groups: dict[tuple[str, int], list[str]] = defaultdict(list)
    for index, path in enumerate(files, start=1):
        digest = sha256_file(path)
        size = path.stat().st_size
        relative = str(path.relative_to(ROOT))
        hashes[relative] = (digest, size)
        groups[(digest, size)].append(relative)
        if index % 100 == 0:
            print(f"File hashes: {index}/{len(files)}", flush=True)
    duplicate_rows = []
    recoverable = 0
    group_num = 0
    for (digest, size), paths in sorted(groups.items()):
        if len(paths) < 2:
            continue
        group_num += 1
        recoverable += size * (len(paths) - 1)
        for path in paths:
            duplicate_rows.append({
                "duplicate_group": f"D{group_num:03d}",
                "path": path,
                "size_bytes": size,
                "sha256": digest,
                "copies_in_group": len(paths),
                "potential_reclaim_bytes_if_one_retained": size * (len(paths) - 1),
                "recommendation": "review; retain at least one verified copy; nothing deleted",
            })
    write_csv(OUT / "duplicate_files.csv", duplicate_rows)
    print(f"Hashed {len(files)} files in {time.time()-started:.1f}s; exact duplicate reclaim candidate={recoverable} bytes", flush=True)
    return hashes, duplicate_rows, recoverable


def scan_archives(hashes: dict[str, tuple[str, int]]) -> list[dict]:
    archives = sorted(path for path in ROOT.rglob("*.zip") if path.is_file() and not ignored_path(path))
    rows = []
    expected_names = set(EXPECTED_SHA256)
    video_names = {path.name for path in VIDEO_DIR.glob("*.avi")}
    for archive in archives:
        rel = str(archive.relative_to(ROOT))
        digest, size = hashes.get(rel, (sha256_file(archive), archive.stat().st_size))
        nested = []
        entry_count = 0
        bad_member = ""
        crc_status = "not_checked"
        tar_checks = []
        try:
            with zipfile.ZipFile(archive) as zf:
                entry_count = len(zf.infolist())
                bad_member = zf.testzip() or ""
                crc_status = "ok" if not bad_member else f"bad_crc:{bad_member}"
                for info in zf.infolist():
                    if not info.filename.lower().endswith((".tgz", ".tar.gz")):
                        continue
                    tar_digest = hashlib.sha256()
                    member_names = []
                    tar_error = ""
                    try:
                        with zf.open(info) as source:
                            # Hash the nested archive bytes while tarfile streams/decompresses it.
                            class HashReader:
                                def read(self, n=-1):
                                    data = source.read(n)
                                    tar_digest.update(data)
                                    return data

                            reader = HashReader()
                            with tarfile.open(fileobj=reader, mode="r|gz") as tf:
                                for member in tf:
                                    if member.isfile():
                                        member_names.append(member.name)
                            while source.read(CHUNK):
                                pass
                    except Exception as exc:  # archive damage must be reported, not hidden
                        tar_error = f"{type(exc).__name__}: {exc}"
                    avi_members = [Path(name).name for name in member_names if Path(name).suffix.lower() == ".avi"]
                    missing = sorted(set(avi_members) - video_names)
                    nested.append({
                        "name": info.filename,
                        "compressed_bytes": info.compress_size,
                        "uncompressed_bytes": info.file_size,
                        "sha256": tar_digest.hexdigest(),
                        "tar_file_count": len(member_names),
                        "avi_count": len(avi_members),
                        "avi_missing_from_extracted": len(missing),
                        "tar_status": "ok" if not tar_error else tar_error,
                    })
                    tar_checks.append(tar_error or "ok")
        except Exception as exc:
            crc_status = f"zip_error:{type(exc).__name__}: {exc}"
        expected = EXPECTED_SHA256.get(archive.name, "")
        expected_match = "not_listed" if not expected else ("match" if digest == expected else "mismatch")
        rows.append({
            "path": rel,
            "size_bytes": size,
            "sha256": digest,
            "entries": entry_count,
            "zip_crc_status": crc_status,
            "nested_archives": json.dumps(nested, ensure_ascii=False),
            "nested_tar_status": ";".join(tar_checks),
            "official_readme_sha256": expected,
            "official_checksum_match": expected_match,
        })
        print(f"Archive checked: {rel}: {crc_status}; entries={entry_count}", flush=True)
    write_csv(OUT / "archive_audit.csv", rows)
    return rows


def parse_annotations(path: Path, class_ids: set[int]) -> tuple[list[tuple[int, int, int]], list[str]]:
    segments = []
    issues = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        return [], [f"read_error:{type(exc).__name__}"]
    for line_no, raw in enumerate(lines, start=1):
        value = raw.strip()
        if not value:
            continue
        fields = [part.strip() for part in value.split(",")]
        if len(fields) != 3:
            issues.append(f"line_{line_no}:wrong_field_count")
            continue
        try:
            class_id, start, end = map(int, fields)
        except ValueError:
            issues.append(f"line_{line_no}:non_integer")
            continue
        if class_id not in class_ids:
            issues.append(f"line_{line_no}:unknown_class_{class_id}")
        if start < 1 or end < start:
            issues.append(f"line_{line_no}:invalid_interval_{start}_{end}")
        segments.append((class_id, start, end))
    return segments, issues


def validate_video(path: Path, expected_frames: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    decoded = 0
    first_fail = ""
    if opened:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                first_fail = decoded + 1
                break
            decoded += 1
    cap.release()
    tail_results = []
    if opened and decoded != expected_frames:
        candidates = sorted({max(1, decoded - 1), decoded, decoded + 1, expected_frames - 1, expected_frames})
        for frame_index in candidates:
            if frame_index < 1:
                continue
            test_cap = cv2.VideoCapture(str(path))
            test_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index - 1)
            ok, frame = test_cap.read()
            tail_results.append(f"{frame_index}:{int(ok and frame is not None)}")
            test_cap.release()
    issue_codes = []
    if not opened:
        issue_codes.append("cannot_open")
    # AVI raw-frame counts and the IPN HandS fps=30 extracted timeline are
    # different measures. Compare raw metadata only to the actual raw decode;
    # the official HandS timeline is verified separately with ffmpeg -vf fps=30.
    if opened and reported_frames != decoded:
        issue_codes.append("opencv_reported_vs_actual_raw_decode_mismatch")
    if fps <= 0:
        issue_codes.append("invalid_fps")
    if (width, height) != (640, 480):
        issue_codes.append("resolution_not_640x480")
    return {
        "video_id": path.stem,
        "video_path": str(path.relative_to(ROOT)),
        "file_size_bytes": path.stat().st_size,
        "opened": opened,
        "width": width,
        "height": height,
        "fps": fps,
        "opencv_reported_frames": reported_frames,
        "decoded_frames": decoded,
        "frames_ipnhands_expected": expected_frames,
        "frame_count_difference_decoded_minus_expected": "not_comparable_raw_vs_fps30_timeline",
        "first_failed_read_1based": first_fail,
        "tail_random_seek_tests": ";".join(tail_results),
        "video_issue_codes": ";".join(issue_codes),
    }


def inspect_landmarks(path: Path, video_id: str, expected_frames: int, segments: list[tuple[int, int, int]]) -> tuple[dict, dict[int, dict]]:
    result = {
        "video_id": video_id,
        "landmarks_path": str(path.relative_to(ROOT)),
        "json_valid": False,
        "json_frame_keys": 0,
        "expected_frames": expected_frames,
        "missing_frame_keys": 0,
        "extra_or_malformed_keys": 0,
        "detected_frames": 0,
        "zero_hand_frames": 0,
        "one_hand_frames": 0,
        "two_hand_frames": 0,
        "more_than_two_hand_frames": 0,
        "invalid_frame_entries": 0,
        "invalid_hand_entries": 0,
        "invalid_coordinates": 0,
        "detection_rate": 0.0,
        "landmarks_issue_codes": "",
    }
    per_class = defaultdict(lambda: {"annotated_frame_count": 0, "detected_frame_count": 0})
    issues = []
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"nonstandard_json_constant:{value}")))
        if not isinstance(obj, dict):
            raise ValueError("top-level_not_object")
    except Exception as exc:
        result["landmarks_issue_codes"] = f"json_error:{type(exc).__name__}:{exc}"
        return result, per_class
    result["json_valid"] = True
    result["json_frame_keys"] = len(obj)
    found_indices = set()
    frame_hands = {}
    for key, item in obj.items():
        match = re.fullmatch(re.escape(video_id) + r"_(\d{6})\.jpg", key)
        if not match:
            result["extra_or_malformed_keys"] += 1
            continue
        frame_index = int(match.group(1))
        found_indices.add(frame_index)
        if not isinstance(item, dict) or not isinstance(item.get("hand_landmarks"), list):
            result["invalid_frame_entries"] += 1
            continue
        hands = item["hand_landmarks"]
        frame_hands[frame_index] = hands
        if len(hands) == 0:
            result["zero_hand_frames"] += 1
        elif len(hands) == 1:
            result["one_hand_frames"] += 1
            result["detected_frames"] += 1
        elif len(hands) == 2:
            result["two_hand_frames"] += 1
            result["detected_frames"] += 1
        else:
            result["more_than_two_hand_frames"] += 1
            result["detected_frames"] += 1
        for hand in hands:
            if not isinstance(hand, dict) or not isinstance(hand.get("landmarks"), dict):
                result["invalid_hand_entries"] += 1
                continue
            points = hand["landmarks"]
            if set(points) != {str(i) for i in range(21)}:
                result["invalid_hand_entries"] += 1
            for point in points.values():
                if not isinstance(point, list) or len(point) != 3:
                    result["invalid_coordinates"] += 1
                    continue
                if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in point):
                    result["invalid_coordinates"] += 1
    expected_indices = set(range(1, expected_frames + 1))
    result["missing_frame_keys"] = len(expected_indices - found_indices)
    result["extra_or_malformed_keys"] += len(found_indices - expected_indices)
    result["detection_rate"] = result["detected_frames"] / result["json_frame_keys"] if result["json_frame_keys"] else 0.0
    if len(obj) != expected_frames or result["missing_frame_keys"] or result["extra_or_malformed_keys"]:
        issues.append("frame_key_coverage_mismatch")
    if result["invalid_frame_entries"] or result["invalid_hand_entries"] or result["invalid_coordinates"]:
        issues.append("invalid_landmark_values")
    if result["more_than_two_hand_frames"]:
        issues.append("more_than_two_hands")
    # Associate detection outcomes with the annotation class using 1-based inclusive bounds.
    for class_id, start, end in segments:
        expected_span = max(0, end - start + 1)
        stats = per_class[class_id]
        stats["annotated_frame_count"] += expected_span
        stats["detected_frame_count"] += sum(1 for i in range(start, end + 1) if frame_hands.get(i))
    result["landmarks_issue_codes"] = ";".join(issues)
    return result, per_class


def load_classes() -> dict[int, dict[str, str]]:
    rows = {}
    with (ANNOTATION_ROOT / "classes.txt").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rows[int(row["id"])] = {"code": row["code"], "name": row["gesture"]}
    return rows


def run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Project root: {ROOT}", flush=True)
    print("Phase 1/5: streaming hashes and duplicate scan", flush=True)
    hashes, duplicate_rows, recoverable_bytes = inventory_and_hashes()
    print("Phase 2/5: archive CRC and nested TAR checks", flush=True)
    archive_rows = scan_archives(hashes)

    classes = load_classes()
    class_ids = set(classes)
    frame_counts = {}
    with (ANNOTATION_ROOT / "frame_counts.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frame_counts[row["video"]] = {
                "split": row["set"],
                "expected": int(row["frames_ipnhands"]),
                "original": int(row["frames_ipnhand_original"]),
            }
    videos = {path.stem: path for path in VIDEO_DIR.glob("*.avi")}
    annotations = {path.stem: path for path in ANNOTATION_DIR.glob("*.txt")}
    landmarks = {path.stem: path for path in LANDMARK_DIR.glob("*.json")}
    train_ids = [line.strip() for line in (SPLIT_DIR / "train_list.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    test_ids = [line.strip() for line in (SPLIT_DIR / "test_list.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    all_ids = set(videos)
    split_issues = []
    if len(train_ids) != len(set(train_ids)):
        split_issues.append("duplicate_train_ids")
    if len(test_ids) != len(set(test_ids)):
        split_issues.append("duplicate_test_ids")
    if set(train_ids) & set(test_ids):
        split_issues.append("train_test_overlap")
    if set(train_ids) | set(test_ids) != all_ids:
        split_issues.append("split_coverage_mismatch")
    if len(videos) != 200 or len(annotations) != 200 or len(landmarks) != 200:
        split_issues.append("file_count_not_200")
    if set(annotations) != all_ids:
        split_issues.append("annotation_name_set_mismatch")
    if set(landmarks) != all_ids:
        split_issues.append("landmark_name_set_mismatch")
    if set(frame_counts) != all_ids:
        split_issues.append("frame_count_name_set_mismatch")

    prefix = lambda video_id: "_".join(video_id.split("_")[:2]) if len(video_id.split("_")) >= 3 else video_id
    train_prefixes = {prefix(value) for value in train_ids}
    test_prefixes = {prefix(value) for value in test_ids}
    prefix_overlap = sorted(train_prefixes & test_prefixes)

    print(f"Phase 3/5: full sequential video decode ({len(videos)} videos)", flush=True)
    video_rows = []
    for index, video_id in enumerate(sorted(videos), start=1):
        expected = frame_counts.get(video_id, {}).get("expected", 0)
        row = validate_video(videos[video_id], expected)
        row["annotation_file_exists"] = video_id in annotations
        row["landmarks_file_exists"] = video_id in landmarks
        row["frame_counts_row_exists"] = video_id in frame_counts
        video_rows.append(row)
        if index % 10 == 0 or index == len(videos):
            print(f"Videos fully decoded: {index}/{len(videos)}", flush=True)
    write_csv(OUT / "video_validation.csv", video_rows)
    video_by_id = {row["video_id"]: row for row in video_rows}

    print("Phase 4/5: annotation and all-landmark validation", flush=True)
    annotation_rows = []
    landmark_rows = []
    manifest = []
    class_acc = defaultdict(lambda: {"segments": 0, "frames": 0, "durations": [], "train_segments": 0, "test_segments": 0, "train_frames": 0, "test_frames": 0})
    landmark_class_acc = defaultdict(lambda: {"annotated_frame_count": 0, "detected_frame_count": 0})
    for index, video_id in enumerate(sorted(all_ids), start=1):
        expected = frame_counts.get(video_id, {}).get("expected", 0)
        segments, parse_issues = parse_annotations(annotations[video_id], class_ids) if video_id in annotations else ([], ["annotation_file_missing"])
        structural_issues = list(parse_issues)
        prev_end = 0
        for seg_i, (class_id, start, end) in enumerate(segments):
            if end > expected:
                structural_issues.append(f"segment_{seg_i}:end_out_of_expected_range")
            if seg_i == 0 and start != 1:
                structural_issues.append("coverage_does_not_start_at_1")
            if seg_i and start <= prev_end:
                structural_issues.append(f"segment_{seg_i}:overlap_or_unsorted")
            elif seg_i and start > prev_end + 1:
                structural_issues.append(f"segment_{seg_i}:gap")
            prev_end = end
        if segments and segments[-1][2] != expected:
            structural_issues.append("coverage_does_not_end_at_expected_frame")
        if not segments:
            structural_issues.append("no_valid_segments")
        video_info = video_by_id.get(video_id, {})
        decoded = int(video_info.get("decoded_frames", 0))
        # Do not compare annotation indices to raw AVI decode count here: the
        # annotations refer to the separate fps=30 HandS frame timeline.
        unavailable_segments = "N/A_pending_fps30_timeline_check"
        split = "train" if video_id in set(train_ids) else ("test" if video_id in set(test_ids) else "unassigned")
        annotation_rows.append({
            "video_id": video_id,
            "annotation_path": str(annotations[video_id].relative_to(ROOT)) if video_id in annotations else "",
            "segment_count": len(segments),
            "expected_frames_ipnhands": expected,
            "decoded_frames": decoded,
            "unknown_class_segments": sum(1 for cid, _, _ in segments if cid not in class_ids),
            "out_of_bounds_segments_vs_ipnhands_timeline": sum(1 for _, _, end in segments if end > expected),
            "segments_extending_past_decoded_video": unavailable_segments,
            "first_and_last_annotations_cover_timeline": bool(segments and segments[0][1] == 1 and segments[-1][2] == expected),
            "annotation_issue_codes": ";".join(dict.fromkeys(structural_issues)),
        })
        lm_result, class_lm = inspect_landmarks(landmarks[video_id], video_id, expected, segments) if video_id in landmarks else ({"video_id": video_id, "landmarks_issue_codes": "landmarks_file_missing", "json_valid": False, "json_frame_keys": 0, "missing_frame_keys": expected, "extra_or_malformed_keys": 0, "detected_frames": 0, "zero_hand_frames": 0, "one_hand_frames": 0, "two_hand_frames": 0, "more_than_two_hand_frames": 0, "invalid_frame_entries": 0, "invalid_hand_entries": 0, "invalid_coordinates": 0, "detection_rate": 0.0}, {})
        landmark_rows.append(lm_result)
        for class_id, metrics in class_lm.items():
            landmark_class_acc[class_id]["annotated_frame_count"] += metrics["annotated_frame_count"]
            landmark_class_acc[class_id]["detected_frame_count"] += metrics["detected_frame_count"]
        for seg_i, (class_id, start, end) in enumerate(segments):
            duration_frames = max(0, end - start + 1)
            duration_s = duration_frames / 30.0
            acc = class_acc[class_id]
            acc["segments"] += 1
            acc["frames"] += duration_frames
            acc["durations"].append(duration_s)
            split_field = "train" if split == "train" else "test" if split == "test" else None
            if split_field:
                acc[f"{split_field}_segments"] += 1
                acc[f"{split_field}_frames"] += duration_frames
            manifest_row = build_manifest_row(
                video_id=video_id,
                video_path=str(videos[video_id].relative_to(ROOT)) if video_id in videos else "",
                annotation_path=str(annotations[video_id].relative_to(ROOT)) if video_id in annotations else "",
                landmarks_path=str(landmarks[video_id].relative_to(ROOT)) if video_id in landmarks else "",
                split=split,
                class_id=class_id,
                class_code=classes.get(class_id, {}).get("code", "UNKNOWN"),
                class_name=classes.get(class_id, {}).get("name", "UNKNOWN"),
                segment_index=seg_i,
                start_frame=start,
                end_frame=end,
                frames_ipnhands_expected=expected,
                video_frames_decoded=expected,
                landmarks_frame_count=int(lm_result.get("json_frame_keys", 0)),
                video_issue=video_info.get("video_issue_codes", ""),
                landmarks_issue=lm_result.get("landmarks_issue_codes", ""),
            )
            manifest_row["recording_group_prefix_proxy"] = prefix(video_id)
            manifest.append(manifest_row)
        if index % 10 == 0 or index == len(all_ids):
            print(f"Annotations/landmarks checked: {index}/{len(all_ids)}", flush=True)
    write_csv(OUT / "annotation_validation.csv", annotation_rows)
    write_csv(OUT / "landmarks_validation.csv", landmark_rows)
    write_csv(OUT / "dataset_manifest.csv", manifest)

    class_rows = []
    for class_id in sorted(classes):
        acc = class_acc[class_id]
        durations = acc["durations"]
        class_rows.append({
            "class_id": class_id,
            "class_code": classes[class_id]["code"],
            "class_name": classes[class_id]["name"],
            "segments_total": acc["segments"],
            "segments_train": acc["train_segments"],
            "segments_test": acc["test_segments"],
            "annotated_frames_total": acc["frames"],
            "annotated_frames_train": acc["train_frames"],
            "annotated_frames_test": acc["test_frames"],
            "duration_mean_seconds": round(statistics.mean(durations), 4) if durations else "",
            "duration_median_seconds": round(statistics.median(durations), 4) if durations else "",
            "duration_min_seconds": round(min(durations), 4) if durations else "",
            "duration_max_seconds": round(max(durations), 4) if durations else "",
            "landmark_annotated_frames": landmark_class_acc[class_id]["annotated_frame_count"],
            "landmark_detected_frames": landmark_class_acc[class_id]["detected_frame_count"],
            "landmark_detection_rate": round(landmark_class_acc[class_id]["detected_frame_count"] / landmark_class_acc[class_id]["annotated_frame_count"], 6) if landmark_class_acc[class_id]["annotated_frame_count"] else "",
        })
    write_csv(OUT / "class_statistics.csv", class_rows)

    split_summary = {
        "video_count": len(videos),
        "annotation_count": len(annotations),
        "landmarks_count": len(landmarks),
        "official_train_count": len(train_ids),
        "official_test_count": len(test_ids),
        "train_test_overlap_count": len(set(train_ids) & set(test_ids)),
        "split_coverage_difference_count": len(all_ids ^ (set(train_ids) | set(test_ids))),
        "filename_prefix_group_overlap_count": len(prefix_overlap),
        "filename_prefix_group_overlap": prefix_overlap,
        "filename_prefix_group_note": "prefix of first two underscore-separated tokens; no author-confirmed participant mapping found in local docs",
        "split_issues": split_issues,
        "videos_not_matched_to_frame_counts": sorted(all_ids - set(frame_counts)),
        "annotation_ids_not_matching_videos": sorted(set(annotations) ^ all_ids),
        "landmark_ids_not_matching_videos": sorted(set(landmarks) ^ all_ids),
        "main_experiment_class_ids_candidate": list(range(1, 15)),
        "NOG_class_id_retained_in_manifest": 0,
        "validation_policy": "proposed deterministic group split from official train only; official test untouched",
        "source_documentation": str(README_HANDS.relative_to(ROOT)),
    }
    (OUT / "split_audit.json").write_text(json.dumps(split_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Proposed validation fold uses only official train videos and the non-overlapping
    # filename-prefix group as a leakage-reduction proxy, not as verified subject IDs.
    rng = np.random.default_rng(20261113)
    groups: dict[str, list[str]] = defaultdict(list)
    for video_id in sorted(train_ids):
        groups[prefix(video_id)].append(video_id)
    group_names = list(groups)
    rng.shuffle(group_names)
    target = round(len(train_ids) * 0.15)
    val_ids = set()
    for group in group_names:
        if len(val_ids) >= target:
            break
        val_ids.update(groups[group])
    fold_rows = []
    for video_id in sorted(all_ids):
        official = "train" if video_id in set(train_ids) else "test" if video_id in set(test_ids) else "unassigned"
        assigned = "test" if official == "test" else "validation" if video_id in val_ids else "train"
        fold_rows.append({"video_id": video_id, "official_split": official, "proposed_train_val_test": assigned, "group_prefix_proxy": prefix(video_id), "seed": 20261113, "validation_fraction_target": 0.15})
    write_csv(OUT / "train_validation_split.csv", fold_rows)

    # Compact class-count plot; source counts remain in CSV.
    plot_path = OUT / "class_segment_counts.png"
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = [f"{row['class_id']} {row['class_code']}" for row in class_rows]
    ax.bar(labels, [row["segments_total"] for row in class_rows], color="#3b7a57")
    ax.set_ylabel("Annotated segment count")
    ax.set_xlabel("Class")
    ax.set_title("IPN HandS annotated segments by class")
    ax.tick_params(axis="x", rotation=50)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    video_issues = [row for row in video_rows if row["video_issue_codes"]]
    ann_issues = [row for row in annotation_rows if row["annotation_issue_codes"]]
    lm_issues = [row for row in landmark_rows if row.get("landmarks_issue_codes")]
    report = {
        "project_root": str(ROOT),
        "file_count_hashed": len(hashes),
        "archive_count": len(archive_rows),
        "exact_duplicate_group_count": len({row["duplicate_group"] for row in duplicate_rows}),
        "exact_duplicate_candidate_reclaim_bytes": recoverable_bytes,
        "video_count": len(videos),
        "video_issue_count": len(video_issues),
        "video_issues": video_issues,
        "annotation_issue_count": len(ann_issues),
        "annotation_issues": ann_issues,
        "landmarks_issue_count": len(lm_issues),
        "landmarks_issues": lm_issues,
        "segment_count": len(manifest),
        "class_statistics": class_rows,
        "split_summary": split_summary,
        "archive_audit": archive_rows,
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "opencv": cv2.__version__,
    }
    (OUT / "full_audit_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Add independent ffprobe/ffmpeg checks and reconcile report fields against
    # the official 30 fps HandS timeline before presenting summary counts.
    subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_video_timelines.py")], check=True)
    final_report = json.loads((OUT / "full_audit_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "videos": len(videos), "videos_with_issues": final_report["video_issue_count"],
        "annotations_with_issues": len(ann_issues), "landmarks_with_issues": len(lm_issues),
        "segments": len(manifest), "duplicate_groups": report["exact_duplicate_group_count"],
        "potential_duplicate_reclaim_bytes": recoverable_bytes,
        "split_issues": split_issues, "prefix_group_overlap": prefix_overlap,
    }, ensure_ascii=False, indent=2), flush=True)
    print("Full audit outputs written under results/audit", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
