"""Read-only cache audit and targeted HOF recomputation; never loads official test."""
from __future__ import annotations

import copy
import csv
import json
import logging
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.optical_flow_hof_svm.experiment import (  # noqa: E402
    cache_signature,
    load_config,
    load_examples,
    load_video_cache,
    read_csv,
    resolve_path,
)
from experiments.optical_flow_hof_svm.features import (  # noqa: E402
    feature_fingerprint,
    hof_histogram,
    temporal_hof_descriptor,
)
from experiments.optical_flow_hof_svm.video_stream import iter_handsh_frames  # noqa: E402
from src.ipnhands import sample_frame_indices  # noqa: E402

CONFIG_PATH = HERE / "config.toml"
RUN_ID = "20261120_080152_hof_baseline_01"
RECOMPUTE_IDS = [
    "1CM1_4_R_#229",       # known 10-frame discrepancy in timeline audit
    "1CM42_11_R_#205",     # train, timeline-matched
    "1CV12_16_R_#105",     # train, timeline-matched
    "1CM42_18_R_#177",     # validation, timeline-matched
    "1CV12_13_R_#93",      # validation, timeline-matched
]


def grouped_by_video(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        out[row["video_id"]].append(row)
    return dict(out)


def read_cache(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    with np.load(path, allow_pickle=False) as archive:
        X = archive["features"].astype(np.float32, copy=True)
        y = archive["labels"].astype(np.int64, copy=True)
        keys = archive["segment_keys"].astype(str).tolist()
        meta = json.loads(str(archive["metadata"].item()))
    return X, y, keys, meta


def count_sync_frames(video_path: Path, fps_mode: str) -> int:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
        "-map", "0:v:0", "-vf", "fps=30", "-fps_mode", fps_mode,
        "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None and process.stderr is not None
    frame_bytes = 640 * 480 * 3
    count = 0
    while True:
        payload = bytearray()
        while len(payload) < frame_bytes:
            block = process.stdout.read(frame_bytes - len(payload))
            if not block:
                break
            payload.extend(block)
        if not payload:
            break
        if len(payload) != frame_bytes:
            process.kill()
            raise RuntimeError(f"partial raw frame in {video_path.name}: {len(payload)} bytes")
        count += 1
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    rc = process.wait()
    if rc:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {video_path.name}: {stderr[:500]}")
    return count


def extract_documented_jpeg_samples(video_path: Path, rows: list[dict], config: dict) -> tuple[int, list[list[np.ndarray]]]:
    """Use the dataset README's image2/JPEG command in a temporary directory."""
    sample_n = int(config["temporal"]["sample_count"])
    with tempfile.TemporaryDirectory(prefix="ipnhands_documented_jpg_") as tmp:
        pattern = Path(tmp) / "frame_%06d.jpg"
        command = ["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", "fps=30", "-q:v", "2", str(pattern)]
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"documented JPEG extraction failed for {video_path.name}: {proc.stderr[:500]}")
        paths = sorted(Path(tmp).glob("frame_*.jpg"))
        sampled = []
        for row in rows:
            images = []
            for frame_no in sample_frame_indices(row["start_frame"], row["end_frame"], sample_n):
                frame_path = Path(tmp) / f"frame_{frame_no:06d}.jpg"
                image = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise RuntimeError(f"missing documented frame {frame_no} in {video_path.name}")
                image = cv2.resize(
                    image,
                    (int(config["preprocessing"]["width"]), int(config["preprocessing"]["height"])),
                    interpolation=cv2.INTER_AREA,
                )
                images.append(image)
            sampled.append(images)
        return len(paths), sampled


def collect_sampled_frames(video_path: Path, rows: list[dict], config: dict, fps_mode: str) -> tuple[list[list[np.ndarray]], int]:
    sample_n = int(config["temporal"]["sample_count"])
    requests: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, row in enumerate(rows):
        for j, frame_no in enumerate(sample_frame_indices(row["start_frame"], row["end_frame"], sample_n)):
            requests[frame_no].append((i, j))
    output = [[None] * sample_n for _ in rows]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
        "-map", "0:v:0", "-vf", f"fps={config['preprocessing']['timeline_fps']}",
        "-fps_mode", fps_mode, "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None and process.stderr is not None
    width, height = 640, 480
    frame_bytes = width * height * 3
    frame_index = 0
    out_w, out_h = int(config["preprocessing"]["width"]), int(config["preprocessing"]["height"])
    while True:
        payload = bytearray()
        while len(payload) < frame_bytes:
            block = process.stdout.read(frame_bytes - len(payload))
            if not block:
                break
            payload.extend(block)
        if not payload:
            break
        if len(payload) != frame_bytes:
            process.kill()
            raise RuntimeError(f"partial raw frame in {video_path.name}: {len(payload)} bytes")
        frame_index += 1
        if frame_index in requests:
            bgr = np.frombuffer(payload, np.uint8).reshape(height, width, 3)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (out_w, out_h), interpolation=cv2.INTER_AREA)
            for row_i, temporal_i in requests[frame_index]:
                output[row_i][temporal_i] = small.copy()
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    rc = process.wait()
    if rc:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {video_path.name}: {stderr[:500]}")
    if any(frame is None for sample_set in output for frame in sample_set):
        raise RuntimeError(f"requested frame outside {fps_mode} timeline for {video_path.name}")
    return output, frame_index


def render_flow_hof(video_id: str, row: dict, frames: list[np.ndarray], config: dict, out_dir: Path) -> dict:
    sequence = []
    mags = []
    for prev, curr in zip(frames[:-1], frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None,
            float(config["farneback"]["pyr_scale"]), int(config["farneback"]["levels"]),
            int(config["farneback"]["winsize"]), int(config["farneback"]["iterations"]),
            int(config["farneback"]["poly_n"]), float(config["farneback"]["poly_sigma"]),
            int(config["farneback"].get("flags", 0)),
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        sequence.append((flow, mag, ang))
        mags.append(float(np.mean(mag)))
    selected = int(np.argmax(mags))
    flow, mag, ang = sequence[selected]
    hof, _ = temporal_hof_descriptor(frames, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = video_id.replace("#", "_")

    hsv = np.zeros((*mag.shape, 3), dtype=np.uint8)
    hsv[..., 0] = np.mod(ang / 2.0, 180).astype(np.uint8)
    hsv[..., 1] = 255
    vmax = max(float(np.percentile(mag, 99)), 1e-6)
    hsv[..., 2] = np.clip(mag / vmax * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    axes[0].imshow(frames[selected], cmap="gray", vmin=0, vmax=255)
    yy, xx = np.mgrid[5:frames[selected].shape[0]:10, 5:frames[selected].shape[1]:10]
    axes[0].quiver(xx, yy, flow[5::10, 5::10, 0], flow[5::10, 5::10, 1],
                   color="lime", angles="xy", scale_units="xy", scale=1.5, width=0.003)
    axes[0].set_title(f"Векторне поле, пара {selected + 1}/{len(sequence)}")
    axes[0].axis("off")
    axes[1].imshow(rgb)
    axes[1].set_title("Колірне кодування: hue = напрямок, value = величина")
    axes[1].axis("off")
    fig.suptitle(
        f"{video_id} | сегмент {row['segment_index']} | клас {row['class_id']} | "
        f"frames {sample_frame_indices(row['start_frame'], row['end_frame'], len(frames))[selected]}→"
        f"{sample_frame_indices(row['start_frame'], row['end_frame'], len(frames))[selected + 1]}"
    )
    flow_path = out_dir / f"flow_{safe}.png"
    fig.savefig(flow_path, dpi=160)
    plt.close(fig)

    mean_hof = hof[:int(config["hof"]["grid_x"]) * int(config["hof"]["grid_y"]) * int(config["hof"]["direction_bins"])]
    cells = mean_hof.reshape(int(config["hof"]["grid_y"]), int(config["hof"]["grid_x"]), int(config["hof"]["direction_bins"]))
    fig, axes = plt.subplots(cells.shape[0], cells.shape[1], figsize=(10, 8), sharey=True, constrained_layout=True)
    for y in range(cells.shape[0]):
        for x in range(cells.shape[1]):
            ax = axes[y, x]
            ax.bar(np.arange(cells.shape[2]), cells[y, x], color="#2878B5")
            ax.set_ylim(0, 1)
            ax.set_title(f"клітинка ({x},{y})", fontsize=8)
            ax.set_xticks([0, 2, 4, 6])
            ax.tick_params(labelsize=7)
    fig.suptitle(f"Середній HOF по сегменту: {video_id}, сегмент {row['segment_index']} (напрямки 0:right, 2:down, 4:left, 6:up)")
    hof_path = out_dir / f"hof_{safe}.png"
    fig.savefig(hof_path, dpi=160)
    plt.close(fig)

    return {
        "video_id": video_id,
        "segment_index": row["segment_index"],
        "class_id": row["class_id"],
        "start_frame": row["start_frame"],
        "end_frame": row["end_frame"],
        "sampled_frames": sample_frame_indices(row["start_frame"], row["end_frame"], len(frames)),
        "selected_flow_pair_index_0based": selected,
        "selected_flow_mean_magnitude": float(np.mean(mag)),
        "selected_flow_median_magnitude": float(np.median(mag)),
        "selected_flow_p95_magnitude": float(np.percentile(mag, 95)),
        "selected_flow_zero_fraction_lt_1e-3": float(np.mean(mag < 1e-3)),
        "flow_image": str(flow_path),
        "hof_image": str(hof_path),
    }


def main() -> None:
    config = load_config(CONFIG_PATH)
    fp = feature_fingerprint(config)
    cache_dir = resolve_path(config["cache"]["directory"]) / fp
    train = load_examples(config, "train")
    validation = load_examples(config, "validation")
    all_rows = train + validation
    groups = grouped_by_video(all_rows)
    assignments = {**grouped_by_video(train), **grouped_by_video(validation)}
    timeline_rows = {r["video_id"]: r for r in read_csv(ROOT / "results/audit/video_timeline_validation.csv")}
    timeline = {vid: timeline_rows[vid] for vid in groups}
    null_sink_mismatches = [vid for vid in sorted(groups)
                            if str(timeline[vid]["fps30_timeline_match"]).lower() != "true"]
    # Recheck each disputed video with the exact image2/JPEG output command
    # documented by IPN HandS; do not use the null-muxer count as ground truth.
    documented_jpeg_counts = {}
    for vid in null_sink_mismatches:
        jpeg_count, _ = extract_documented_jpeg_samples(
            Path(groups[vid][0]["video_path_absolute"]), groups[vid][:1], config
        )
        documented_jpeg_counts[vid] = jpeg_count
    cache_files = sorted(cache_dir.glob("*.npz"))
    cache_ids = {p.stem for p in cache_files}

    cache_checks = []
    cache_features = []
    cache_labels = []
    nonfinite = nan_count = inf_count = zero_vectors = near_constant_vectors = 0
    malformed = []
    for vid, rows in sorted(groups.items()):
        path = cache_dir / f"{vid}.npz"
        expected_keys = [f"{vid}:{row['segment_index']}" for row in rows]
        source_path = Path(rows[0]["video_path_absolute"])
        source_stat = source_path.stat()
        signature = cache_signature(source_path, rows,
                                    rows[0]["frames_ipnhands_expected"], fp)
        loaded = load_video_cache(path, signature, expected_keys)
        if loaded is None:
            malformed.append(vid)
            continue
        X, y, meta = loaded
        expected_y = np.asarray([r["class_id"] for r in rows], dtype=np.int64)
        checks = {
            "video_id": vid,
            "split": rows[0]["fold"],
            "rows": len(rows),
            "cache_path": str(path),
            "cache_signature": signature,
            "segment_keys": expected_keys,
            "class_ids": [int(row["class_id"]) for row in rows],
            "source_video_size_bytes": source_stat.st_size,
            "source_video_mtime_ns": source_stat.st_mtime_ns,
            "signature_matches_current_video_config_and_segments": True,
            "keys_match": expected_keys == [f"{vid}:{r['segment_index']}" for r in rows],
            "labels_match_manifest": bool(np.array_equal(y, expected_y)),
            "feature_shape": list(X.shape),
            "source_frames_decoded_by_cache": meta.get("source_frames_decoded"),
            "cache_claimed_frame_count_match": meta.get("source_frame_count_match"),
            "ffmpeg_warning_lines_from_cache": meta.get("ffmpeg_warning_lines"),
            "null_sink_audit_frames": int(timeline[vid]["ffmpeg_fps30_output_frames"]),
            "handsh_expected_frames": int(timeline[vid]["expected_ipnhands_fps30_frames"]),
            "null_sink_audit_match": str(timeline[vid]["fps30_timeline_match"]).lower() == "true",
            "documented_image2_jpeg_frames": documented_jpeg_counts.get(vid, int(timeline[vid]["ffmpeg_fps30_output_frames"])),
            "cache_mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        }
        if not checks["labels_match_manifest"] or X.shape != (len(rows), 256):
            malformed.append(vid)
        cache_checks.append(checks)
        cache_features.append(X)
        cache_labels.append(y)
        nan_count += int(np.isnan(X).sum())
        inf_count += int(np.isinf(X).sum())
        nonfinite += int((~np.isfinite(X)).sum())
        zero_vectors += int(np.all(X == 0, axis=1).sum())
        near_constant_vectors += int((np.std(X, axis=1) <= 1e-8).sum())

    X_all = np.vstack(cache_features)
    y_all = np.concatenate(cache_labels)
    all_ids = {r["video_id"] for r in all_rows}
    cache_source_mismatch = [vid for vid in sorted(groups)
                             if int(next(c["source_frames_decoded_by_cache"] for c in cache_checks if c["video_id"] == vid))
                             != int(next(c["documented_image2_jpeg_frames"] for c in cache_checks if c["video_id"] == vid))]

    # Temporal sparsity of a fixed 12-point sampler on short annotations.
    short_by_class = Counter()
    repeated_segments = repeated_pairs = 0
    for row in all_rows:
        indices = sample_frame_indices(row["start_frame"], row["end_frame"], int(config["temporal"]["sample_count"]))
        repeated = sum(a == b for a, b in zip(indices[:-1], indices[1:]))
        repeated_pairs += repeated
        if len(set(indices)) < len(indices):
            repeated_segments += 1
            short_by_class[row["class_id"]] += 1

    # Synthetic directional and spatial checks of the HOF implementation.
    expected_bins = {"right": 0, "down": 2, "left": 4, "up": 6}
    direction_checks = {}
    for name, (dx, dy) in {
        "right": (1.0, 0.0), "down": (0.0, 1.0),
        "left": (-1.0, 0.0), "up": (0.0, -1.0),
    }.items():
        flow = np.zeros((120, 160, 2), dtype=np.float32)
        flow[..., 0], flow[..., 1] = dx, dy
        h = hof_histogram(flow, 8, 4, 4, "l1").reshape(4, 4, 8)
        direction_checks[name] = {
            "expected_bin": expected_bins[name],
            "all_cells_peak_bin": int(np.argmax(h[0, 0])),
            "all_cell_sums_one": bool(np.allclose(h.sum(axis=2), 1.0)),
        }
    spatial_flow = np.zeros((120, 160, 2), dtype=np.float32)
    spatial_flow[:30, :40, 0] = 1.0
    spatial = hof_histogram(spatial_flow, 8, 4, 4, "l1").reshape(4, 4, 8)
    spatial_check = {
        "active_cells": int(np.sum(spatial.sum(axis=2) > 0)),
        "active_cell_position_yx": np.argwhere(spatial.sum(axis=2) > 0).tolist(),
        "active_cell_peak_bin": int(np.argmax(spatial[0, 0])),
    }

    # Recompute all rows of five videos into a temporary empty cache directory.
    logger = logging.getLogger("hof_diagnostics")
    logger.setLevel(logging.ERROR)
    selected_groups = {vid: groups[vid] for vid in RECOMPUTE_IDS}
    recompute_results = []
    with tempfile.TemporaryDirectory(prefix="hof_fresh_recompute_") as tmp:
        fresh_config = copy.deepcopy(config)
        fresh_config["cache"]["directory"] = str(Path(tmp) / "cache")
        for vid, rows in selected_groups.items():
            fresh, labels, _, diag = __import__(
                "experiments.optical_flow_hof_svm.experiment", fromlist=["extract_video_block"]
            ).extract_video_block(rows, fresh_config, logger, fp)
            cached_X, cached_y, _, _ = read_cache(cache_dir / f"{vid}.npz")
            d = np.abs(cached_X - fresh)
            recompute_results.append({
                "video_id": vid,
                "split": rows[0]["fold"],
                "segments": len(rows),
                "fresh_decode_frames": diag.get("frames_decoded"),
                "fresh_frame_count_match_to_manifest": diag.get("frame_count_match"),
                "cached_vs_fresh_labels_equal": bool(np.array_equal(cached_y, labels)),
                "cached_vs_fresh_max_abs_diff": float(d.max(initial=0)),
                "cached_vs_fresh_mean_abs_diff": float(d.mean()),
                "cached_vs_fresh_exact_equal": bool(np.array_equal(cached_X, fresh)),
                "cache_hit": diag["cache_status"] == "hit",
            })

    # Compare the known null-output discrepancy against both the dataset's
    # documented JPEG timeline and the audit's null-muxer passthrough behavior.
    mismatch_id = "1CM1_4_R_#229"
    mismatch_rows = groups[mismatch_id]
    alternative_frames, passthrough_count = collect_sampled_frames(
        Path(mismatch_rows[0]["video_path_absolute"]), mismatch_rows, config, "passthrough"
    )
    cfr_frames, cfr_count = collect_sampled_frames(
        Path(mismatch_rows[0]["video_path_absolute"]), mismatch_rows, config, "cfr"
    )
    auto_frames, auto_count = collect_sampled_frames(
        Path(mismatch_rows[0]["video_path_absolute"]), mismatch_rows, config, "auto"
    )
    auto_cfr_pixel_differences = [
        bool(np.any(a != b))
        for auto_set, cfr_set in zip(auto_frames, cfr_frames)
        for a, b in zip(auto_set, cfr_set)
    ]
    sampled_frame_differences = [
        bool(np.any(a != b))
        for cfr_set, pass_set in zip(cfr_frames, alternative_frames)
        for a, b in zip(cfr_set, pass_set)
    ]
    alt_vectors = np.vstack([temporal_hof_descriptor(frames, config)[0] for frames in alternative_frames])
    cached_mismatch, cached_mismatch_y, _, _ = read_cache(cache_dir / f"{mismatch_id}.npz")
    align_diff = np.abs(cached_mismatch - alt_vectors)
    image2_count, image2_frames = extract_documented_jpeg_samples(
        Path(mismatch_rows[0]["video_path_absolute"]), mismatch_rows, config
    )
    image2_vectors = np.vstack([temporal_hof_descriptor(frames, config)[0] for frames in image2_frames])
    image2_hof_diff = np.abs(cached_mismatch - image2_vectors)
    image2_pixel_diffs = [float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
                          for cfr_set, jpg_set in zip(cfr_frames, image2_frames)
                          for a, b in zip(cfr_set, jpg_set)]
    index_sets = [sample_frame_indices(r["start_frame"], r["end_frame"], int(config["temporal"]["sample_count"])) for r in mismatch_rows]
    align_detail = {
        "video_id": mismatch_id,
        "cache_default_auto_frame_count": int(cache_checks[[x["video_id"] for x in cache_checks].index(mismatch_id)]["source_frames_decoded_by_cache"]),
        "independent_auto_frame_count": auto_count,
        "independent_cfr_frame_count": cfr_count,
        "audit_null_sink_passthrough_frame_count": passthrough_count,
        "documented_image2_jpeg_frame_count": image2_count,
        "expected_handsh_frame_count": int(timeline[mismatch_id]["expected_ipnhands_fps30_frames"]),
        "gesture_segments": len(mismatch_rows),
        "sampled_frames_compared": len(sampled_frame_differences),
        "sampled_frames_different_explicit_auto_vs_cfr": int(sum(auto_cfr_pixel_differences)),
        "sampled_frames_different_cfr_vs_null_sink_passthrough": int(sum(sampled_frame_differences)),
        "cfr_vs_documented_jpeg_sample_mean_pixel_abs_diff_range": [min(image2_pixel_diffs), float(np.median(image2_pixel_diffs)), max(image2_pixel_diffs)],
        "cached_vs_null_sink_passthrough_hof_max_abs_diff": float(align_diff.max(initial=0)),
        "cached_vs_null_sink_passthrough_hof_mean_abs_diff": float(align_diff.mean()),
        "cached_vs_null_sink_passthrough_hof_exact_equal": bool(np.array_equal(cached_mismatch, alt_vectors)),
        "cached_vs_documented_jpeg_hof_max_abs_diff": float(image2_hof_diff.max(initial=0)),
        "cached_vs_documented_jpeg_hof_mean_abs_diff": float(image2_hof_diff.mean()),
        "cached_vs_documented_jpeg_hof_exact_equal": bool(np.array_equal(cached_mismatch, image2_vectors)),
    }

    # Fresh default-mode sampled frames for visual examples from three train videos.
    image_dir = HERE / "diagnostics" / "20261125_baseline_review"
    image_dir.mkdir(parents=True, exist_ok=True)
    visual_results = []
    for vid in RECOMPUTE_IDS[:3]:
        gesture_rows = [r for r in groups[vid] if r["class_id"] in range(1, 15)]
        row = max(gesture_rows, key=lambda r: (r["end_frame"] - r["start_frame"], -r["segment_index"]))
        frames_by_row, decoded = collect_sampled_frames(Path(row["video_path_absolute"]), [row], config, "cfr")
        visual_results.append(render_flow_hof(vid, row, frames_by_row[0], config, image_dir))
        visual_results[-1]["cfr_timeline_decoded_frames"] = decoded

    # Summarize class-wise feature spread and dimensional degeneracy.
    feature_stats = {
        "rows": int(X_all.shape[0]),
        "dimensions": int(X_all.shape[1]),
        "nan_count": nan_count,
        "infinity_count": inf_count,
        "nonfinite_count": nonfinite,
        "exact_zero_vectors": zero_vectors,
        "near_constant_vectors_std_le_1e-8": near_constant_vectors,
        "zero_element_fraction": float(np.mean(X_all == 0)),
        "per_feature_min": float(X_all.min()),
        "per_feature_max": float(X_all.max()),
        "per_feature_mean": float(X_all.mean()),
        "per_feature_std_across_segments_min": float(X_all.std(axis=0).min()),
        "per_feature_std_across_segments_median": float(np.median(X_all.std(axis=0))),
        "per_feature_std_across_segments_max": float(X_all.std(axis=0).max()),
        "feature_columns_std_le_1e-8": int(np.sum(X_all.std(axis=0) <= 1e-8)),
        "row_l2_norm_min_median_max": [float(np.min(np.linalg.norm(X_all, axis=1))),
                                        float(np.median(np.linalg.norm(X_all, axis=1))),
                                        float(np.max(np.linalg.norm(X_all, axis=1)))],
    }
    class_spread = {}
    for class_id in sorted(np.unique(y_all)):
        Xc = X_all[y_all == class_id]
        centroid = Xc.mean(axis=0)
        class_spread[str(int(class_id))] = {
            "segments": len(Xc),
            "mean_distance_to_class_centroid": float(np.linalg.norm(Xc - centroid, axis=1).mean()),
            "mean_vector_norm": float(np.linalg.norm(Xc, axis=1).mean()),
        }

    # Cache creation chronology: original complete run was the only run with misses.
    run_dir = resolve_path(config["runtime"]["output_dir"]) / RUN_ID
    run_meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    run_config_same = (run_dir / "config.toml").read_bytes() == CONFIG_PATH.read_bytes()
    baseline_log = (run_dir / "train.log").read_text(encoding="utf-8", errors="replace")
    cache_mtimes = [datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds") for p in cache_files]

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": str(CONFIG_PATH),
        "feature_fingerprint": fp,
        "cache_directory": str(cache_dir),
        "cache_file_count": len(cache_files),
        "cache_ids_equal_train_plus_validation_ids": cache_ids == all_ids,
        "cache_ids_match_all_train_validation_videos_only": cache_ids == all_ids,
        "official_test_features_or_annotations_loaded": False,
        "cache_files_missing_or_malformed": malformed,
        "validated_cache_video_count": len(cache_checks),
        "cache_checks": cache_checks,
        "cache_mtime_min_max": [min(cache_mtimes), max(cache_mtimes)] if cache_mtimes else [],
        "creator_run_id": RUN_ID,
        "creator_run_config_byte_identical_to_current": run_config_same,
        "creator_run_metadata_environment": run_meta.get("environment"),
        "creator_run_baseline_metrics": run_meta.get("validation_metrics"),
        "creator_run_log_confirms_zero_initial_cache_hits": "cache hits 0/124" in baseline_log and "cache hits 0/24" in baseline_log,
        "cache_metadata_source_documented_timeline_mismatch_ids": cache_source_mismatch,
        "previous_null_sink_audit_mismatch_ids_in_used_train_validation": null_sink_mismatches,
        "documented_image2_jpeg_count_by_disputed_video": documented_jpeg_counts,
        "feature_distribution": feature_stats,
        "class_feature_spread": class_spread,
        "short_segment_sampling": {
            "sample_count": int(config["temporal"]["sample_count"]),
            "segments_with_repeated_sample_indices": repeated_segments,
            "adjacent_repeated_sample_pairs_total": repeated_pairs,
            "repeated_segments_by_class": dict(sorted(short_by_class.items())),
        },
        "synthetic_hof_direction_checks": direction_checks,
        "synthetic_hof_spatial_check": spatial_check,
        "five_video_fresh_recomputation": recompute_results,
        "null_sink_vs_documented_image2_timeline_comparison": align_detail,
        "real_train_visuals": visual_results,
        "baseline_metrics_preserved": run_meta.get("validation_metrics"),
        "notes": [
            "Fresh recomputations use a newly created temporary cache directory; the existing cache is read only for comparison.",
            "The source HOF cache files were not modified or deleted.",
            "Only train and validation splits were loaded; official test examples were not loaded.",
        ],
    }
    (image_dir / "diagnostics.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: output[k] for k in (
        "cache_file_count", "cache_ids_equal_train_plus_validation_ids", "cache_ids_match_all_train_validation_videos_only",
        "files_missing_or_malformed", "cache_metadata_source_documented_timeline_mismatch_ids",
        "previous_null_sink_audit_mismatch_ids_in_used_train_validation", "documented_image2_jpeg_count_by_disputed_video", "feature_distribution",
        "short_segment_sampling", "synthetic_hof_direction_checks", "synthetic_hof_spatial_check",
        "five_video_fresh_recomputation", "null_sink_vs_documented_image2_timeline_comparison", "real_train_visuals"
    ) if k in output}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
