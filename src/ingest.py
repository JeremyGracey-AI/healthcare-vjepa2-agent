"""Video ingestion layer.

Accepts video files (MP4, WebM) or URLs, samples frames at configurable FPS,
and chunks long videos into 64-frame segments for V-JEPA 2.
"""

from __future__ import annotations

import subprocess
import json
from pathlib import Path

import numpy as np
import torch

from src.models import VideoMetadata


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Extract metadata from a video file using ffprobe."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    probe = json.loads(result.stdout)

    video_stream = next(
        s for s in probe["streams"] if s["codec_type"] == "video"
    )
    fps_parts = video_stream["r_frame_rate"].split("/")
    fps = int(fps_parts[0]) / int(fps_parts[1])

    return VideoMetadata(
        filename=video_path.name,
        duration_seconds=float(probe["format"]["duration"]),
        resolution=(int(video_stream["width"]), int(video_stream["height"])),
        fps=fps,
        codec=video_stream["codec_name"],
        total_frames=int(float(probe["format"]["duration"]) * fps),
    )


def load_video_frames(
    video_path: str | Path,
    target_fps: float = 2.0,
) -> torch.Tensor:
    """Load video and sample frames at target FPS.

    Returns:
        Tensor of shape (T, C, H, W) with uint8 values.
    """
    try:
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(str(video_path))
        total_frames = decoder.metadata.num_frames
        duration = decoder.metadata.duration_seconds
        source_fps = total_frames / duration

        stride = max(1, int(source_fps / target_fps))
        indices = list(range(0, total_frames, stride))
        frames = decoder.get_frames_at(indices=indices).data
        return frames
    except ImportError:
        # Fallback: torchvision io
        from torchvision.io import read_video

        video, _, info = read_video(str(video_path), pts_unit="sec")
        # video shape: (T, H, W, C) -> (T, C, H, W)
        video = video.permute(0, 3, 1, 2)
        source_fps = info["video_fps"]
        stride = max(1, int(source_fps / target_fps))
        return video[::stride]


def chunk_frames(
    frames: torch.Tensor,
    chunk_size: int = 64,
    overlap: int = 8,
) -> list[torch.Tensor]:
    """Split frames into overlapping chunks for V-JEPA 2 processing.

    Args:
        frames: Tensor of shape (T, C, H, W).
        chunk_size: Frames per chunk (V-JEPA 2 expects 64).
        overlap: Overlapping frames between chunks for continuity.

    Returns:
        List of tensors, each (chunk_size, C, H, W).
    """
    total = frames.shape[0]
    if total <= chunk_size:
        # Pad with repeated last frame if under chunk_size
        if total < chunk_size:
            pad = frames[-1:].repeat(chunk_size - total, 1, 1, 1)
            frames = torch.cat([frames, pad], dim=0)
        return [frames]

    chunks = []
    step = chunk_size - overlap
    for start in range(0, total - chunk_size + 1, step):
        chunks.append(frames[start : start + chunk_size])

    # Handle remainder
    if chunks and (start + chunk_size) < total:
        last_chunk = frames[-chunk_size:]
        chunks.append(last_chunk)

    return chunks
