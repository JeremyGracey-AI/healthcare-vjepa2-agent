"""Procedure step detection and temporal boundary segmentation.

Analyzes V-JEPA 2 features to identify when one procedural step ends
and the next begins. Uses cosine similarity between consecutive
feature vectors to detect transitions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models import ProcedureStep


def compute_similarity_timeline(
    features: list[torch.Tensor],
    chunk_duration: float,
) -> list[float]:
    """Compute cosine similarity between consecutive chunk features.

    Large drops in similarity indicate step transitions.

    Args:
        features: Per-chunk feature tensors from the encoder.
        chunk_duration: Duration of each chunk in seconds.

    Returns:
        List of similarity scores between consecutive chunks.
    """
    if len(features) < 2:
        return []

    similarities = []
    for i in range(len(features) - 1):
        # Pool patch features to a single vector per chunk
        feat_a = features[i].mean(dim=1)  # (1, hidden_dim)
        feat_b = features[i + 1].mean(dim=1)
        sim = F.cosine_similarity(feat_a, feat_b).item()
        similarities.append(sim)

    return similarities


def detect_boundaries(
    similarities: list[float],
    threshold: float = 0.85,
) -> list[int]:
    """Find chunk indices where step transitions occur.

    A boundary is detected where similarity drops below threshold.

    Args:
        similarities: Cosine similarities between consecutive chunks.
        threshold: Similarity below this value marks a boundary.

    Returns:
        List of chunk indices where new steps begin.
    """
    boundaries = [0]  # First chunk always starts a step
    for i, sim in enumerate(similarities):
        if sim < threshold:
            boundaries.append(i + 1)
    return boundaries


def build_procedure_steps(
    boundaries: list[int],
    total_chunks: int,
    chunk_duration: float,
    labels: list[str] | None = None,
    descriptions: list[str] | None = None,
    confidences: list[float] | None = None,
) -> list[ProcedureStep]:
    """Convert boundary indices into ProcedureStep objects.

    Labels and descriptions are placeholders until the LLM fills them in.

    Args:
        boundaries: Chunk indices where steps begin.
        total_chunks: Total number of chunks in the video.
        chunk_duration: Duration of each chunk in seconds.
        labels: Optional labels from LLM (one per step).
        descriptions: Optional descriptions from LLM (one per step).
        confidences: Optional confidence scores (one per step).

    Returns:
        List of ProcedureStep objects.
    """
    steps = []
    for i, start_chunk in enumerate(boundaries):
        end_chunk = boundaries[i + 1] if i + 1 < len(boundaries) else total_chunks
        start_time = start_chunk * chunk_duration
        end_time = end_chunk * chunk_duration

        label = labels[i] if labels else f"Step {i + 1}"
        desc = descriptions[i] if descriptions else "Pending LLM analysis"
        conf = confidences[i] if confidences else 0.5

        steps.append(ProcedureStep(
            step_number=i + 1,
            label=label,
            description=desc,
            start_time=round(start_time, 2),
            end_time=round(end_time, 2),
            confidence=round(conf, 3),
        ))

    return steps
