from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import cv2
import numpy as np


def feature_parameters(config: dict[str, Any]) -> dict[str, Any]:
    """Select only parameters that change extracted HOF features."""
    hof = dict(config["hof"])
    # Preserve the original feature fingerprint for legacy pooled configs,
    # including old TOMLs that do not define either of these keys.
    temporal_mode = hof.get("temporal_mode", "pooled")
    if temporal_mode == "pooled":
        hof.pop("temporal_mode", None)
        hof.pop("temporal_bins", None)
    return {
        "preprocessing": config["preprocessing"],
        "temporal": config["temporal"],
        "farneback": config["farneback"],
        "hof": hof,
        "algorithm_version": config["cache"]["algorithm_version"],
    }


def feature_fingerprint(config_or_parameters: dict[str, Any]) -> str:
    params = (
        feature_parameters(config_or_parameters)
        if {"preprocessing", "temporal", "farneback", "hof", "cache"} <= set(config_or_parameters)
        else config_or_parameters
    )
    payload = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hof_feature_length(config: dict[str, Any]) -> int:
    hof = config["hof"]
    per_step = int(hof["grid_x"]) * int(hof["grid_y"]) * int(hof["direction_bins"])
    pool = hof["temporal_pooling"]
    if not pool or any(value not in {"mean", "std"} for value in pool):
        raise ValueError("temporal_pooling must contain mean and/or std")
    mode = hof.get("temporal_mode", "pooled")
    if mode not in {"pooled", "bins"}:
        raise ValueError("temporal_mode must be 'pooled' or 'bins'")
    if mode == "pooled":
        length = per_step * len(pool)
    else:
        bins = int(hof.get("temporal_bins", 0))
        if bins < 1:
            raise ValueError("temporal_bins must be >= 1 when temporal_mode='bins'")
        length = per_step * len(pool) * bins
    if hof.get("motion_energy_enabled", False):
        if mode != "bins":
            raise ValueError("motion energy is supported only with temporal_mode='bins'")
        length += int(hof["grid_x"]) * int(hof["grid_y"]) * int(hof["temporal_bins"])
    return length


def validate_feature_config(config: dict[str, Any]) -> None:
    width, height = int(config["preprocessing"]["width"]), int(config["preprocessing"]["height"])
    gx, gy = int(config["hof"]["grid_x"]), int(config["hof"]["grid_y"])
    bins = int(config["hof"]["direction_bins"])
    if width <= 0 or height <= 0 or gx <= 0 or gy <= 0 or bins < 2:
        raise ValueError("Image/grid dimensions must be positive and direction_bins >= 2")
    if width % gx or height % gy:
        raise ValueError("Resized dimensions must be divisible by the HOF spatial grid")
    if int(config["temporal"]["sample_count"]) < 2:
        raise ValueError("At least two temporal samples are required for optical flow")
    if config["hof"]["cell_normalization"] not in {"l1", "none"}:
        raise ValueError("cell_normalization must be 'l1' or 'none'")
    mode = config["hof"].get("temporal_mode", "pooled")
    if mode == "bins":
        bin_count = int(config["hof"].get("temporal_bins", 0))
        if bin_count < 1:
            raise ValueError("temporal_bins must be >= 1 when temporal_mode='bins'")
        if int(config["temporal"]["sample_count"]) - 1 < bin_count:
            raise ValueError(
                "temporal_mode='bins' requires at least one flow vector per bin; "
                "increase sample_count or decrease temporal_bins"
            )
    if config["hof"].get("motion_energy_enabled", False):
        if mode != "bins":
            raise ValueError("motion energy requires temporal_mode='bins'")
        if config["hof"].get("motion_energy_transform", "log1p") != "log1p":
            raise ValueError("motion_energy_transform must be 'log1p'")
        if config["hof"].get("motion_energy_interval_normalization", "none") != "none":
            raise ValueError("Only motion-energy interval normalization='none' is supported")
    hof_feature_length(config)


def calculate_farneback(prev_gray: np.ndarray, next_gray: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    if prev_gray.ndim != 2 or next_gray.ndim != 2:
        raise ValueError("Farneback inputs must be 2D grayscale images")
    if prev_gray.shape != next_gray.shape:
        raise ValueError("Farneback image shapes must match")
    if prev_gray.dtype != np.uint8 or next_gray.dtype != np.uint8:
        raise ValueError("Farneback inputs must be uint8")
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None,
        float(params["pyr_scale"]), int(params["levels"]), int(params["winsize"]),
        int(params["iterations"]), int(params["poly_n"]), float(params["poly_sigma"]),
        int(params.get("flags", 0)),
    )
    if flow.shape != (*prev_gray.shape, 2) or not np.isfinite(flow).all():
        raise ValueError("Farneback returned invalid flow values")
    return flow.astype(np.float32, copy=False)


def hof_histogram(
    flow: np.ndarray,
    direction_bins: int,
    grid_x: int,
    grid_y: int,
    cell_normalization: str = "l1",
) -> np.ndarray:
    """Return magnitude-weighted, spatial-cell HOF for one flow field.

    Angles use image coordinates: +x is right (0 degrees), +y is down
    (90 degrees), -x is left (180 degrees), and -y is up (270 degrees).
    """
    if flow.ndim != 3 or flow.shape[2] != 2 or not np.isfinite(flow).all():
        raise ValueError("flow must be a finite HxWx2 array")
    height, width = flow.shape[:2]
    if width % grid_x or height % grid_y:
        raise ValueError("flow dimensions must be divisible by grid dimensions")
    if direction_bins < 2:
        raise ValueError("direction_bins must be at least 2")
    if cell_normalization not in {"l1", "none"}:
        raise ValueError("cell_normalization must be 'l1' or 'none'")

    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    bin_indices = np.floor(np.mod(angle, 360.0) * direction_bins / 360.0).astype(np.int32)
    bin_indices %= direction_bins
    cell_h, cell_w = height // grid_y, width // grid_x
    result = np.zeros((grid_y, grid_x, direction_bins), dtype=np.float32)
    for row in range(grid_y):
        ys = slice(row * cell_h, (row + 1) * cell_h)
        for col in range(grid_x):
            xs = slice(col * cell_w, (col + 1) * cell_w)
            hist = np.bincount(
                bin_indices[ys, xs].ravel(),
                weights=magnitude[ys, xs].ravel(),
                minlength=direction_bins,
            ).astype(np.float32)
            if cell_normalization == "l1":
                norm = float(hist.sum())
                if norm > 0:
                    hist /= norm
            result[row, col] = hist
    if not np.isfinite(result).all():
        raise ValueError("HOF contains NaN or infinity")
    return result.reshape(-1)


def cell_mean_magnitude(flow: np.ndarray, grid_x: int, grid_y: int) -> np.ndarray:
    """Mean raw flow magnitude per spatial cell, before HOF L1 normalization."""
    if flow.ndim != 3 or flow.shape[2] != 2 or not np.isfinite(flow).all():
        raise ValueError("flow must be a finite HxWx2 array")
    height, width = flow.shape[:2]
    if grid_x < 1 or grid_y < 1 or width % grid_x or height % grid_y:
        raise ValueError("flow dimensions must be divisible by positive grid dimensions")
    magnitude = np.hypot(flow[..., 0], flow[..., 1])
    if not np.isfinite(magnitude).all():
        raise ValueError("flow magnitude contains NaN or infinity")
    cell_h, cell_w = height // grid_y, width // grid_x
    means = np.empty((grid_y, grid_x), dtype=np.float32)
    for row in range(grid_y):
        ys = slice(row * cell_h, (row + 1) * cell_h)
        for col in range(grid_x):
            xs = slice(col * cell_w, (col + 1) * cell_w)
            means[row, col] = float(magnitude[ys, xs].mean(dtype=np.float64))
    if not np.isfinite(means).all():
        raise ValueError("Cell mean magnitudes contain NaN or infinity")
    return means.reshape(-1)


def pool_temporal_motion_energy(sequence: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Average raw per-transition cell magnitudes within ordered bins, then log1p."""
    hof = config["hof"]
    if sequence.ndim != 2 or sequence.shape[0] < 1:
        raise ValueError("Motion-energy sequence must be a non-empty 2D array")
    if not np.isfinite(sequence).all() or np.any(sequence < 0):
        raise ValueError("Motion-energy sequence must contain finite non-negative values")
    cells = int(hof["grid_x"]) * int(hof["grid_y"])
    if sequence.shape[1] != cells:
        raise ValueError(f"Motion-energy sequence width must be {cells}, got {sequence.shape[1]}")
    bin_count = int(hof["temporal_bins"])
    if sequence.shape[0] < bin_count:
        raise ValueError(
            f"Cannot form {bin_count} non-empty temporal bins from "
            f"{sequence.shape[0]} motion-energy vectors"
        )
    blocks = np.array_split(sequence, bin_count)
    if any(block.shape[0] == 0 for block in blocks):
        raise ValueError("temporal motion-energy partition produced an empty block")
    # Average magnitudes first, then apply log1p. This yields one value per
    # temporal bin and spatial cell; intervals between sampled frames are not
    # normalized, so values represent displacement per sampled transition.
    result = np.concatenate([block.mean(axis=0) for block in blocks])
    result = np.log1p(result).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("Motion-energy descriptor contains NaN or infinity")
    return result


def pool_temporal_hof(sequence: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    """Pool per-transition HOF vectors, optionally preserving ordered time bins.

    In ``bins`` mode, np.array_split creates consecutive, non-empty blocks.
    With 11 transitions and 3 bins their lengths are 4, 4, and 3. Each block
    contributes the configured statistics in order (mean then std by default).
    """
    if sequence.ndim != 2 or sequence.shape[0] < 1:
        raise ValueError("HOF sequence must be a non-empty 2D array")
    if not np.isfinite(sequence).all():
        raise ValueError("HOF sequence contains NaN or infinity")
    hof = config["hof"]
    per_step = int(hof["grid_x"]) * int(hof["grid_y"]) * int(hof["direction_bins"])
    if sequence.shape[1] != per_step:
        raise ValueError(f"HOF sequence width must be {per_step}, got {sequence.shape[1]}")
    pool = hof["temporal_pooling"]
    mode = hof.get("temporal_mode", "pooled")

    if mode == "pooled":
        # Keep the legacy arithmetic and feature ordering unchanged.
        pooled = []
        for statistic in pool:
            if statistic == "mean":
                pooled.append(sequence.mean(axis=0))
            elif statistic == "std":
                pooled.append(sequence.std(axis=0))
            else:
                raise ValueError(f"Unsupported temporal pooling value: {statistic}")
    elif mode == "bins":
        bin_count = int(hof["temporal_bins"])
        if sequence.shape[0] < bin_count:
            raise ValueError(
                f"Cannot form {bin_count} non-empty temporal bins from "
                f"{sequence.shape[0]} HOF vectors"
            )
        blocks = np.array_split(sequence, bin_count)
        if any(block.shape[0] == 0 for block in blocks):
            raise ValueError("temporal bin partition produced an empty block")
        pooled = []
        for block in blocks:
            for statistic in pool:
                if statistic == "mean":
                    pooled.append(block.mean(axis=0))
                elif statistic == "std":
                    pooled.append(block.std(axis=0))
                else:
                    raise ValueError(f"Unsupported temporal pooling value: {statistic}")
    else:
        raise ValueError(f"Unsupported temporal_mode: {mode}")

    result = np.concatenate(pooled).astype(np.float32, copy=False)
    expected_size = per_step * len(pool)
    if mode == "bins":
        expected_size *= int(hof["temporal_bins"])
    if result.size != expected_size or not np.isfinite(result).all():
        raise ValueError("Temporal HOF descriptor has invalid size or non-finite values")
    return result


def temporal_hof_descriptor(
    sampled_gray_frames: list[np.ndarray],
    config: dict[str, Any],
) -> tuple[np.ndarray, float]:
    """Calculate Farneback + HOF over consecutive *sampled* frames.

    The sampled frames need not be adjacent in the original HandS timeline.
    """
    validate_feature_config(config)
    expected = int(config["temporal"]["sample_count"])
    if len(sampled_gray_frames) != expected:
        raise ValueError(f"Expected {expected} sampled frames, received {len(sampled_gray_frames)}")
    if not sampled_gray_frames:
        raise ValueError("No sampled frames supplied")
    shape = sampled_gray_frames[0].shape
    if any(frame.ndim != 2 or frame.shape != shape or frame.dtype != np.uint8 for frame in sampled_gray_frames):
        raise ValueError("All sampled frames must be same-shaped uint8 grayscale images")

    vectors = []
    motion_energy_vectors = []
    started = time.perf_counter()
    for previous, current in zip(sampled_gray_frames[:-1], sampled_gray_frames[1:]):
        flow = calculate_farneback(previous, current, config["farneback"])
        if config["hof"].get("motion_energy_enabled", False):
            motion_energy_vectors.append(cell_mean_magnitude(
                flow,
                grid_x=int(config["hof"]["grid_x"]),
                grid_y=int(config["hof"]["grid_y"]),
            ))
        vectors.append(hof_histogram(
            flow,
            direction_bins=int(config["hof"]["direction_bins"]),
            grid_x=int(config["hof"]["grid_x"]),
            grid_y=int(config["hof"]["grid_y"]),
            cell_normalization=config["hof"]["cell_normalization"],
        ))
    flow_hof_seconds = time.perf_counter() - started
    sequence = np.vstack(vectors)
    result = pool_temporal_hof(sequence, config)
    if config["hof"].get("motion_energy_enabled", False):
        motion_energy = pool_temporal_motion_energy(np.vstack(motion_energy_vectors), config)
        result = np.concatenate((result, motion_energy)).astype(np.float32, copy=False)
        if result.size != hof_feature_length(config) or not np.isfinite(result).all():
            raise ValueError("Combined HOF and motion-energy descriptor is invalid")
    return result, flow_hof_seconds
