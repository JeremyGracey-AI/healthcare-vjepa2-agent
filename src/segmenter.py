"""Procedure step detection and temporal boundary segmentation.

Analyzes V-JEPA 2 features to identify when one procedural step ends
and the next begins. Uses cosine similarity between consecutive
feature vectors to detect transitions, with adaptive thresholding.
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
        feat_a = features[i].mean(dim=1)  # (1, hidden_dim)
        feat_b = features[i + 1].mean(dim=1)
        sim = F.cosine_similarity(feat_a, feat_b).item()
        similarities.append(sim)

    return similarities


def detect_boundaries(
    similarities: list[float],
    threshold: float | None = None,
    min_steps: int = 2,
    max_steps: int = 10,
) -> list[int]:
    """Find chunk indices where step transitions occur.

    Uses adaptive thresholding: if no explicit threshold is given,
    computes mean - 1*std as the cutoff, then clamps the result
    to produce between min_steps and max_steps boundaries.

    Args:
        similarities: Cosine similarities between consecutive chunks.
        threshold: Fixed threshold. If None, uses adaptive method.
        min_steps: Minimum number of steps to detect.
        max_steps: Maximum number of steps to detect.

    Returns:
        List of chunk indices where new steps begin.
    """
    if not similarities:
        return [0]

    if threshold is None:
        mean = sum(similarities) / len(similarities)
        variance = sum((s - mean) ** 2 for s in similarities) / len(similarities)
        std = variance ** 0.5
        threshold = mean - std

    # Sort similarities to find the biggest drops
    indexed = sorted(enumerate(similarities), key=lambda x: x[1])

    boundaries = {0}  # First chunk always starts a step
    for idx, sim in indexed:
        if sim < threshold:
            boundaries.add(idx + 1)

    # Ensure we have at least min_steps
    if len(boundaries) < min_steps:
        for idx, sim in indexed:
            boundaries.add(idx + 1)
            if len(boundaries) >= min_steps:
                break

    # Cap at max_steps
    if len(boundaries) > max_steps:
        # Keep only the ones with lowest similarity (biggest transitions)
        sorted_bounds = sorted(boundaries)
        # Always keep 0, then pick top transitions
        top_transitions = {0}
        for idx, sim in indexed:
            top_transitions.add(idx + 1)
            if len(top_transitions) >= max_steps:
                break
        boundaries = top_transitions

    return sorted(boundaries)


def compute_step_confidences(
    similarities: list[float],
    boundaries: list[int],
) -> list[float]:
    """Compute confidence scores for each detected step.

    Steps bounded by larger similarity drops get higher confidence.
    """
    if not similarities:
        return [0.5]

    mean_sim = sum(similarities) / len(similarities)
    confidences = []

    for i, start in enumerate(boundaries):
        if start > 0:
            # Confidence based on how much similarity dropped at this boundary
            drop = mean_sim - similarities[start - 1]
            conf = min(1.0, max(0.3, 0.5 + drop * 2))
        else:
            conf = 0.8  # First step gets decent confidence
        confidences.append(round(conf, 3))

    return confidences


def build_procedure_steps(
    boundaries: list[int],
    total_chunks: int,
    chunk_duration: float,
    labels: list[str] | None = None,
    descriptions: list[str] | None = None,
    confidences: list[float] | None = None,
) -> list[ProcedureStep]:
    """Convert boundary indices into ProcedureStep objects.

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
