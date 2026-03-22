"""Quick integration test: Video -> V-JEPA 2 features -> print shape.

This is the "first integration test" from the project plan (step 10).
Confirms the full pipeline works end-to-end on your hardware.
"""

import torch
from pathlib import Path

from src.encoder import load_model, extract_features, get_device
from src.ingest import get_video_metadata, load_video_frames, chunk_frames


def main():
    video_path = Path("data/sample_videos/bowling.mp4")
    if not video_path.exists():
        print(f"Sample video not found at {video_path}")
        print("Download with: curl -L 'https://huggingface.co/datasets/nateraw/kinetics-mini/resolve/main/val/bowling/-WH-lxmGJVY_000005_000015.mp4' -o data/sample_videos/bowling.mp4")
        return

    device = get_device()
    print(f"Device: {device}")

    # Step 1: Video metadata
    print("\n--- Video Metadata ---")
    meta = get_video_metadata(video_path)
    print(f"  File: {meta.filename}")
    print(f"  Duration: {meta.duration_seconds:.1f}s")
    print(f"  Resolution: {meta.resolution}")
    print(f"  FPS: {meta.fps:.0f}")

    # Step 2: Load frames
    print("\n--- Frame Loading ---")
    frames = load_video_frames(video_path, target_fps=2.0)
    print(f"  Sampled frames: {frames.shape}")

    # Step 3: Chunk
    print("\n--- Chunking ---")
    chunks = chunk_frames(frames, chunk_size=64)
    print(f"  Chunks: {len(chunks)}, each {chunks[0].shape}")

    # Step 4: Load model and extract features
    print("\n--- V-JEPA 2 Feature Extraction ---")
    model, processor = load_model(variant="fast")

    features = extract_features(model, processor, chunks[0])
    print(f"  Feature shape: {features.shape}")
    print(f"  Feature dtype: {features.dtype}")
    print(f"  Feature stats: mean={features.mean():.4f}, std={features.std():.4f}")

    print("\n--- SUCCESS ---")
    print("V-JEPA 2 is working on your machine!")
    print(f"  Model: ViT-L (326M params)")
    print(f"  Device: {device}")
    print(f"  Output: {features.shape[1]} patches x {features.shape[2]} hidden dim")


if __name__ == "__main__":
    main()
