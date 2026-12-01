"""Small, deterministic readers and validation helpers for IPN HandS."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class Segment:
    class_id: int
    start_frame: int
    end_frame: int

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1


def video_id_from_name(name: str | Path) -> str:
    """Return a video ID without extension; preserve the # suffix used by IPN."""
    return Path(name).stem


def parse_annotation_lines(lines: Iterable[str], class_ids=range(15)) -> list[Segment]:
    """Parse 1-based inclusive ``class_id, start_frame, end_frame`` rows."""
    allowed = set(class_ids)
    segments: list[Segment] = []
    for line_no, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3:
            raise ValueError(f"line {line_no}: expected 3 comma-separated integers")
        try:
            class_id, start, end = map(int, fields)
        except ValueError as exc:
            raise ValueError(f"line {line_no}: non-integer annotation field") from exc
        if class_id not in allowed:
            raise ValueError(f"line {line_no}: unknown class_id {class_id}")
        if start < 1 or end < start:
            raise ValueError(f"line {line_no}: invalid 1-based inclusive interval {start}:{end}")
        segments.append(Segment(class_id, start, end))
    return segments


def read_annotation_file(path: str | Path, class_ids=range(15)) -> list[Segment]:
    return parse_annotation_lines(Path(path).read_text(encoding="utf-8-sig").splitlines(), class_ids)


def validate_segments(segments: list[Segment], frame_count: int) -> list[str]:
    """Return validation codes; no annotation values are changed."""
    issues: list[str] = []
    if not segments:
        return ["empty_annotations"]
    for index, segment in enumerate(segments):
        if segment.start_frame < 1 or segment.end_frame < segment.start_frame:
            issues.append(f"invalid_interval:{index}")
        if segment.end_frame > frame_count:
            issues.append(f"end_out_of_bounds:{index}")
        if index:
            previous = segments[index - 1]
            if segment.start_frame <= previous.end_frame:
                issues.append(f"overlap_or_unsorted:{index}")
            elif segment.start_frame > previous.end_frame + 1:
                issues.append(f"gap:{index}")
    if segments[0].start_frame != 1:
        issues.append("coverage_does_not_start_at_1")
    if segments[-1].end_frame != frame_count:
        issues.append("coverage_does_not_end_at_frame_count")
    return issues


def read_split(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def validate_splits(train_ids: Iterable[str], test_ids: Iterable[str], all_ids: Iterable[str]) -> list[str]:
    train, test, all_videos = list(train_ids), list(test_ids), set(all_ids)
    issues: list[str] = []
    if len(train) != len(set(train)):
        issues.append("duplicate_train_ids")
    if len(test) != len(set(test)):
        issues.append("duplicate_test_ids")
    if set(train) & set(test):
        issues.append("train_test_overlap")
    if (set(train) | set(test)) != all_videos:
        issues.append("split_coverage_mismatch")
    return issues


def sample_frame_indices(start_frame: int, end_frame: int, num_samples: int) -> list[int]:
    """Evenly sample inclusive 1-based indices; repeated indices are allowed."""
    if start_frame < 1 or end_frame < start_frame or num_samples < 1:
        raise ValueError("invalid interval or sample count")
    if num_samples == 1:
        return [(start_frame + end_frame) // 2]
    return np.rint(np.linspace(start_frame, end_frame, num_samples)).astype(int).tolist()


def read_frame_at(video_path: str | Path, frame_index: int):
    """Read one 1-based frame from the raw AVI decode timeline (not HandS fps=30)."""
    if frame_index < 1:
        raise ValueError("frame_index is 1-based and must be >= 1")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise IOError(f"cannot open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index - 1)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise IOError(f"cannot decode frame {frame_index} from {video_path}")
        return frame
    finally:
        cap.release()


def iter_handsh_frames(video_path: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield frames after the official IPN HandS fps=30 temporal conversion.

    This streaming reader aligns frame indices with HandS annotations and
    precomputed landmarks. It does not create JPEGs or other temporary files.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to read the IPN HandS fps=30 timeline")
    width, height = 640, 480
    frame_bytes = width * height * 3
    command = [
        ffmpeg, "-v", "error", "-i", str(video_path), "-vf", "fps=30",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert process.stdout is not None
    index = 0
    try:
        while True:
            chunks = bytearray()
            while len(chunks) < frame_bytes:
                block = process.stdout.read(frame_bytes - len(chunks))
                if not block:
                    break
                chunks.extend(block)
            if not chunks:
                break
            if len(chunks) != frame_bytes:
                raise IOError(f"truncated raw frame from ffmpeg: {len(chunks)} of {frame_bytes} bytes")
            index += 1
            yield index, np.frombuffer(chunks, dtype=np.uint8).reshape(height, width, 3)
        return_code = process.wait()
        if return_code:
            raise IOError(f"ffmpeg HandS frame conversion failed ({return_code})")
    finally:
        if process.poll() is None:
            if process.stdout:
                process.stdout.close()
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdout:
            process.stdout.close()


def read_handsh_frame_at(video_path: str | Path, frame_index: int) -> np.ndarray:
    """Read one 1-based frame from the official HandS fps=30 timeline."""
    if frame_index < 1:
        raise ValueError("frame_index is 1-based and must be >= 1")
    frames = iter_handsh_frames(video_path)
    try:
        for index, frame in frames:
            if index == frame_index:
                return frame
    finally:
        frames.close()
    raise IOError(f"HandS fps=30 frame {frame_index} is unavailable in {video_path}")


def iter_video_frames(video_path: str | Path, start_frame: int = 1, end_frame: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield sequential decoded frames using 1-based inclusive frame indices."""
    if start_frame < 1 or (end_frame is not None and end_frame < start_frame):
        raise ValueError("invalid 1-based frame interval")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise IOError(f"cannot open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
        index = start_frame
        while end_frame is None or index <= end_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield index, frame
            index += 1
    finally:
        cap.release()


def load_landmarks(path: str | Path) -> dict:
    """Load one video's JSON; callers should keep at most one video in memory."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("landmarks top-level value must be an object keyed by frame filename")
    return value


def frame_landmarks(data: dict, video_id: str, frame_index: int) -> list[dict]:
    """Return detected hands for a frame; [] is a valid no-detection value."""
    if frame_index < 1:
        raise ValueError("frame_index is 1-based and must be >= 1")
    key = f"{video_id}_{frame_index:06d}.jpg"
    item = data.get(key)
    if item is None:
        raise KeyError(key)
    if not isinstance(item, dict):
        raise ValueError(f"invalid frame entry for {key}")
    hands = item.get("hand_landmarks")
    if not isinstance(hands, list):
        raise ValueError(f"hand_landmarks must be a list for {key}")
    return hands


def validate_split_subject_proxy(train_ids: Iterable[str], test_ids: Iterable[str]) -> dict:
    """Compare coarse filename prefixes; these are not verified subject IDs."""
    def prefix(video_id: str) -> str:
        parts = video_id.split("_")
        return "_".join(parts[:2]) if len(parts) >= 3 else video_id

    train_groups = {prefix(value) for value in train_ids}
    test_groups = {prefix(value) for value in test_ids}
    return {
        "train_prefixes": sorted(train_groups),
        "test_prefixes": sorted(test_groups),
        "overlap": sorted(train_groups & test_groups),
        "interpretation": "filename-prefix proxy only; not proof of participant identity",
    }


def read_frame_counts(path: str | Path) -> dict[str, dict[str, int | str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return {
            row["video"]: {
                "set": row["set"],
                "frames_ipnhands": int(row["frames_ipnhands"]),
                "frames_ipnhand_original": int(row["frames_ipnhand_original"]),
            }
            for row in csv.DictReader(stream)
        }


def build_manifest_row(
    *, video_id: str, video_path: str, annotation_path: str, landmarks_path: str,
    split: str, class_id: int, class_code: str, class_name: str,
    segment_index: int, start_frame: int, end_frame: int,
    frames_ipnhands_expected: int, video_frames_decoded: int,
    landmarks_frame_count: int, video_issue: str = "", landmarks_issue: str = "",
) -> dict:
    """Create one segment-level manifest row without altering source annotations."""
    segment = Segment(class_id, start_frame, end_frame)
    issues = []
    if start_frame < 1 or end_frame < start_frame or end_frame > frames_ipnhands_expected:
        issues.append("invalid_annotation_interval")
    if end_frame > video_frames_decoded:
        issues.append("extends_past_fully_decoded_video")
    return {
        "video_id": video_id,
        "video_path": video_path,
        "annotation_path": annotation_path,
        "landmarks_path": landmarks_path,
        "split": split,
        "class_id": class_id,
        "class_code": class_code,
        "class_name": class_name,
        "segment_index": segment_index,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "frame_count": segment.frame_count,
        "duration_seconds_at_30fps": round(segment.frame_count / 30.0, 6),
        "frames_ipnhands_expected": frames_ipnhands_expected,
        "video_frames_decoded": video_frames_decoded,
        "landmarks_frame_count": landmarks_frame_count,
        "segment_validation_status": "ok" if not issues else ";".join(issues),
        "video_validation_status": video_issue,
        "landmarks_validation_status": landmarks_issue,
    }
