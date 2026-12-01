from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Iterator

import numpy as np


class VideoDecodeError(RuntimeError):
    pass


def _read_exact(stream, count: int) -> bytes:
    result = bytearray()
    while len(result) < count:
        chunk = stream.read(count - len(result))
        if not chunk:
            break
        result.extend(chunk)
    return bytes(result)


def iter_handsh_frames(
    video_path: str | Path,
    width: int,
    height: int,
    logger: logging.Logger,
    diagnostics: dict,
    fps: int = 30,
) -> Iterator[tuple[int, np.ndarray]]:
    """Decode a video exactly once into the configured HandS timeline.

    Frames are streamed as BGR arrays; this iterator never stores a full video
    or writes intermediate JPEG files. Frame indices returned are 1-based.
    """
    path = Path(video_path)
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if not path.is_file():
        diagnostics["error"] = f"video_not_found:{path}"
        raise VideoDecodeError(diagnostics["error"])
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        diagnostics["error"] = "ffmpeg_not_found_in_PATH"
        raise VideoDecodeError(diagnostics["error"])

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "warning", "-i", str(path),
        "-map", "0:v:0", "-vf", f"fps={fps}", "-an",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1024 * 1024)
    if process.stdout is None or process.stderr is None:
        process.kill()
        raise VideoDecodeError("failed_to_open_ffmpeg_pipes")

    warning_count = 0
    warning_lock = threading.Lock()
    conversion_notice_logged = False

    def drain_stderr() -> None:
        nonlocal warning_count, conversion_notice_logged
        assert process.stderr is not None
        for raw_line in iter(process.stderr.readline, b""):
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            with warning_lock:
                warning_count += 1
            # This swscale notice is benign and may repeat many times; retain
            # one informational line per video. All other decoder messages
            # remain fully logged for diagnosis.
            if "No accelerated colorspace conversion found" in line:
                if not conversion_notice_logged:
                    logger.info("ffmpeg[%s]: %s", path.name, line)
                    conversion_notice_logged = True
            else:
                logger.warning("ffmpeg[%s]: %s", path.name, line)

    stderr_thread = threading.Thread(target=drain_stderr, name=f"ffmpeg-stderr-{path.stem}", daemon=True)
    stderr_thread.start()
    frame_bytes = width * height * 3
    frame_index = 0
    try:
        while True:
            raw = _read_exact(process.stdout, frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                message = f"truncated_frame_bytes:{len(raw)}_expected:{frame_bytes}_after_frame:{frame_index}"
                diagnostics["error"] = message
                raise VideoDecodeError(f"{path.name}: {message}")
            frame_index += 1
            diagnostics["frames_decoded"] = frame_index
            yield frame_index, np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        return_code = process.wait()
        stderr_thread.join()
        diagnostics["ffmpeg_return_code"] = return_code
        diagnostics["warning_lines"] = warning_count
        if return_code != 0:
            message = f"ffmpeg_return_code:{return_code}"
            diagnostics["error"] = message
            raise VideoDecodeError(f"{path.name}: {message}")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdout:
            process.stdout.close()
        if process.stderr:
            process.stderr.close()
        if stderr_thread.is_alive():
            stderr_thread.join(timeout=1)

