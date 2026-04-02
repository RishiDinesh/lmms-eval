from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

ATTENTION_PATTERN_FILENAME = "full_attention_heads.tsv"
ATTENTION_CONFIG_FILENAME = "config.json"
AUTO_FPS_SHORT_VIDEO = 0.5
AUTO_FPS_LONG_VIDEO = 0.2
AUTO_FPS_DURATION_THRESHOLD_SECONDS = 1800


@dataclass(frozen=True)
class VideoSamplingPlan:
    duration_seconds: float
    actual_fps: Optional[float]
    target_frames: int


def normalize_attention_dir(attn_path: Union[str, Path]) -> Path:
    raw_path = Path(attn_path).expanduser()
    attn_dir = raw_path.parent if raw_path.name == ATTENTION_PATTERN_FILENAME else raw_path
    attn_dir = attn_dir.resolve(strict=False)

    if not attn_dir.exists():
        raise FileNotFoundError(f"Attention pattern directory does not exist: {attn_dir}")
    if not attn_dir.is_dir():
        raise NotADirectoryError(f"Attention pattern path must resolve to a directory: {attn_dir}")

    pattern_path = attn_dir / ATTENTION_PATTERN_FILENAME
    config_path = attn_dir / ATTENTION_CONFIG_FILENAME
    if not pattern_path.is_file():
        raise FileNotFoundError(f"Missing attention pattern file: {pattern_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing DuoAttention config file: {config_path}")

    return attn_dir


def extract_experiment_name(attn_path: Union[str, Path]) -> str:
    return normalize_attention_dir(attn_path).name


def resolve_attention_dir(attn_dir: Optional[Union[str, Path]], attn_load_dir: Optional[Union[str, Path]] = None) -> Optional[Path]:
    if attn_dir is None and attn_load_dir is None:
        return None

    if attn_dir is not None and attn_load_dir is not None:
        primary = normalize_attention_dir(attn_dir)
        alias = normalize_attention_dir(attn_load_dir)
        if primary != alias:
            raise ValueError(f"`attn_dir` and `attn_load_dir` refer to different directories: {primary} != {alias}")
        return primary

    return normalize_attention_dir(attn_dir or attn_load_dir)


def resolve_sampling_fps(fps: Optional[Union[str, float]], duration_seconds: float) -> Optional[float]:
    if fps is None:
        return None
    if isinstance(fps, str):
        normalized = fps.strip().lower()
        if normalized == "auto":
            if duration_seconds > AUTO_FPS_DURATION_THRESHOLD_SECONDS:
                return AUTO_FPS_LONG_VIDEO
            return AUTO_FPS_SHORT_VIDEO
        return float(normalized)
    return float(fps)


def compute_video_sampling_plan(
    *,
    total_frames: int,
    duration_seconds: float,
    fps: Optional[Union[str, float]],
    max_frames_num: Optional[int],
    cap_fps_sampling: bool = False,
) -> VideoSamplingPlan:
    if total_frames <= 0:
        raise ValueError(f"Expected total_frames > 0, got {total_frames}")
    if duration_seconds <= 0:
        raise ValueError(f"Expected duration_seconds > 0, got {duration_seconds}")

    frame_cap = None if max_frames_num is None else max(1, int(max_frames_num))
    actual_fps = resolve_sampling_fps(fps, duration_seconds)
    if actual_fps is None:
        target_frames = total_frames
    else:
        target_frames = max(1, math.ceil(duration_seconds * actual_fps))

    target_frames = min(total_frames, target_frames)
    if frame_cap is not None and (actual_fps is None or cap_fps_sampling):
        target_frames = min(target_frames, frame_cap)

    return VideoSamplingPlan(
        duration_seconds=duration_seconds,
        actual_fps=actual_fps,
        target_frames=target_frames,
    )


def probe_video_metadata(video_path: Union[str, Path]) -> tuple[int, float]:
    try:
        import av
    except ModuleNotFoundError as exc:
        raise ImportError("Video metadata probing requires `av`. Install PyAV to evaluate videos with this model.") from exc

    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        total_frames = int(stream.frames or 0)
        frame_rate = float(stream.average_rate) if stream.average_rate is not None else None

        duration_seconds = None
        if total_frames > 0 and frame_rate and frame_rate > 0:
            duration_seconds = total_frames / frame_rate
        elif stream.duration is not None and stream.time_base is not None:
            duration_seconds = float(stream.duration * stream.time_base)
            if total_frames <= 0 and frame_rate and frame_rate > 0:
                total_frames = max(1, int(round(duration_seconds * frame_rate)))

        if total_frames <= 0:
            raise ValueError(f"Could not determine frame count for video: {video_path}")
        if duration_seconds is None or duration_seconds <= 0:
            raise ValueError(f"Could not determine duration for video: {video_path}")

        return total_frames, duration_seconds
    finally:
        container.close()
