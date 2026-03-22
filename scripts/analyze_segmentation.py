"""Analyze segmentation quality across test videos.

Prints similarity timelines and tests different thresholds
to calibrate the boundary detection.
"""

import sys
from pathlib import Path

import torch

from src.encoder import load_model, extract_features_from_chunks
from src.ingest import load_video_frames, chunk_frames, get_video_metadata
from src.segmenter import compute_similarity_timeline, detect_boundaries


def analyze(video_path: str):
    path = Path(video_path)
    meta = get_video_metadata(path)
    print(f"\n{'='*60}")
    print(f"Video: {meta.filename} ({meta.duration_seconds:.1f}s, {meta.resolution})")

    frames = load_video_frames(path, target_fps=2.0)
    print(f"Frames sampled: {frames.shape[0]}")

    # Use smaller chunks for finer segmentation
    chunks = chunk_frames(frames, chunk_size=16, overlap=4)
    chunk_duration = 16 / 2.0  # 8 seconds per chunk
    print(f"Chunks: {len(chunks)} (16 frames each, {chunk_duration:.0f}s)")

    model, processor = load_model(variant="fast")
    features = extract_features_from_chunks(model, processor, chunks)

    sims = compute_similarity_timeline(features, chunk_duration)

    print(f"\nSimilarity timeline ({len(sims)} transitions):")
    for i, s in enumerate(sims):
        bar = "#" * int(s * 50)
        marker = " <<<" if s < 0.92 else ""
        t = (i + 1) * chunk_duration
        print(f"  {t:5.0f}s | {s:.4f} {bar}{marker}")

    print(f"\nStats: min={min(sims):.4f}, max={max(sims):.4f}, mean={sum(sims)/len(sims):.4f}")

    # Test different thresholds
    for thresh in [0.98, 0.95, 0.92, 0.90, 0.85]:
        bounds = detect_boundaries(sims, threshold=thresh)
        print(f"  threshold={thresh:.2f}: {len(bounds)} steps")


def main():
    videos = sys.argv[1:] if len(sys.argv) > 1 else list(Path("data/sample_videos").glob("*.mp4"))

    if not videos:
        print("No videos found. Provide paths or place videos in data/sample_videos/")
        return

    for v in videos:
        analyze(str(v))


if __name__ == "__main__":
    main()
