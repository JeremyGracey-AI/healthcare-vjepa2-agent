"""End-to-end orchestration: video in, EducationPackage out.

This is the main entry point that ties together ingestion, encoding,
segmentation, and content generation into a single pipeline.
"""

from __future__ import annotations

from pathlib import Path

from src.encoder import extract_features_from_chunks, load_model
from src.generator import build_education_package
from src.ingest import chunk_frames, get_video_metadata, load_video_frames
from src.models import EducationPackage
from src.segmenter import (
    build_procedure_steps,
    compute_similarity_timeline,
    compute_step_confidences,
    detect_boundaries,
)


def analyze_video(
    video_path: str | Path,
    model_variant: str = "fast",
    target_fps: float = 2.0,
    chunk_size: int = 16,
    chunk_overlap: int = 4,
    boundary_threshold: float | None = None,
    use_llm: bool = True,
) -> EducationPackage:
    """Run the full pipeline on a video file.

    Pipeline: Video -> Frames -> Chunks -> V-JEPA 2 Features ->
              Segmentation -> LLM Content -> EducationPackage

    Args:
        video_path: Path to the input video file.
        model_variant: 'fast' (ViT-L) or 'quality' (ViT-G).
        target_fps: Frame sampling rate.
        chunk_size: Frames per chunk (16 for finer segmentation).
        chunk_overlap: Overlapping frames between chunks.
        boundary_threshold: Cosine similarity threshold. None = adaptive.
        use_llm: Whether to use Claude API for content generation.

    Returns:
        Complete EducationPackage with all generated content.
    """
    video_path = Path(video_path)
    print(f"Analyzing: {video_path.name}")

    # Step 1: Get video metadata
    print("1/5 Extracting metadata...")
    metadata = get_video_metadata(video_path)
    print(f"     {metadata.duration_seconds:.1f}s, {metadata.resolution}, {metadata.fps:.0f}fps")

    # Step 2: Load and sample frames
    print("2/5 Loading video frames...")
    frames = load_video_frames(video_path, target_fps=target_fps)
    print(f"     Sampled {frames.shape[0]} frames at {target_fps} fps")

    # Step 3: Chunk frames and extract features
    print("3/5 Extracting V-JEPA 2 features...")
    chunks = chunk_frames(frames, chunk_size=chunk_size, overlap=chunk_overlap)
    chunk_duration = chunk_size / target_fps
    print(f"     {len(chunks)} chunks, {chunk_duration:.1f}s each")

    model, processor = load_model(variant=model_variant)
    features = extract_features_from_chunks(model, processor, chunks)
    print(f"     Feature shape: {features[0].shape}")

    # Step 4: Segment into procedure steps
    print("4/5 Detecting procedure steps...")
    similarities = compute_similarity_timeline(features, chunk_duration)

    if similarities:
        mean_sim = sum(similarities) / len(similarities)
        min_sim = min(similarities)
        print(f"     Similarity range: {min_sim:.4f} - {max(similarities):.4f} (mean: {mean_sim:.4f})")

    boundaries = detect_boundaries(similarities, threshold=boundary_threshold)
    confidences = compute_step_confidences(similarities, boundaries)

    # Try LLM-generated labels
    labels = None
    descriptions = None
    if use_llm:
        try:
            from src.generator import generate_step_labels_with_llm
            labels, descriptions = generate_step_labels_with_llm(
                metadata, boundaries, len(chunks), chunk_duration
            )
            print(f"     LLM generated labels for {len(boundaries)} steps")
        except Exception as e:
            print(f"     LLM labeling skipped: {e}")

    steps = build_procedure_steps(
        boundaries, len(chunks), chunk_duration,
        labels=labels, descriptions=descriptions, confidences=confidences,
    )
    print(f"     Detected {len(steps)} steps")

    # Step 5: Generate educational content
    print("5/5 Generating educational content...")
    package = build_education_package(metadata, steps, use_llm=use_llm)

    print(f"\nDone! Generated:")
    print(f"  - {len(package.steps)} procedure steps")
    print(f"  - {len(package.quiz)} quiz questions")
    print(f"  - {len(package.safety_notes)} safety notes")
    print(f"  - {len(package.key_moments)} key moments")

    return package


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python -m src.pipeline <video_path> [model_variant]")
        sys.exit(1)

    video = sys.argv[1]
    variant = sys.argv[2] if len(sys.argv) > 2 else "fast"

    result = analyze_video(video, model_variant=variant)
    print("\n" + "=" * 60)
    print(json.dumps(result.model_dump(), indent=2, default=str))
