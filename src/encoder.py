"""V-JEPA 2 model loading and feature extraction.

Uses the HuggingFace Transformers implementation with SDPA attention,
which works on Apple Silicon MPS (no xformers dependency).
"""

from __future__ import annotations

import torch
from transformers import AutoModel, AutoVideoProcessor


# Start with ViT-L for fast prototyping; switch to ViT-G for production
MODEL_VARIANTS = {
    "fast": "facebook/vjepa2-vitl-fpc64-256",       # 326M params, 256px
    "quality": "facebook/vjepa2-vitg-fpc64-384",     # 1.03B params, 384px
    "classify": "facebook/vjepa2-vitg-fpc64-384-ssv2",  # 1.13B, action classification
}


def get_device() -> torch.device:
    """Select the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(
    variant: str = "fast",
    device: torch.device | None = None,
) -> tuple[AutoModel, AutoVideoProcessor]:
    """Load V-JEPA 2 encoder and video processor.

    Args:
        variant: One of 'fast' (ViT-L), 'quality' (ViT-G), or 'classify'.
        device: Target device. Auto-detected if None.

    Returns:
        (model, processor) tuple ready for inference.
    """
    if device is None:
        device = get_device()

    model_name = MODEL_VARIANTS[variant]
    print(f"Loading {model_name} on {device}...")

    processor = AutoVideoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.float32,  # MPS works best with float32
        attn_implementation="sdpa",  # Scaled dot-product attention (no xformers)
    )
    model = model.to(device).eval()

    print(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
    return model, processor


def extract_features(
    model: AutoModel,
    processor: AutoVideoProcessor,
    video_frames: torch.Tensor,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Extract dense feature vectors from a video chunk.

    Args:
        model: Loaded V-JEPA 2 model.
        processor: Video preprocessor.
        video_frames: Tensor of shape (T, C, H, W).
        device: Target device. Uses model's device if None.

    Returns:
        Patch-wise feature tensor of shape (1, num_patches, hidden_dim).
    """
    if device is None:
        device = next(model.parameters()).device

    inputs = processor(video_frames, return_tensors="pt")
    pixel_values = inputs["pixel_values_videos"].to(device)

    with torch.inference_mode():
        outputs = model(pixel_values)

    return outputs.last_hidden_state


def extract_features_from_chunks(
    model: AutoModel,
    processor: AutoVideoProcessor,
    chunks: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Process multiple video chunks and return per-chunk features.

    Args:
        model: Loaded V-JEPA 2 model.
        processor: Video preprocessor.
        chunks: List of frame tensors, each (64, C, H, W).

    Returns:
        List of feature tensors, one per chunk.
    """
    features = []
    for i, chunk in enumerate(chunks):
        print(f"  Processing chunk {i + 1}/{len(chunks)}...")
        feat = extract_features(model, processor, chunk)
        features.append(feat.cpu())
    return features
