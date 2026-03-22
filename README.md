# Healthcare AI Education Agent

**Powered by V-JEPA 2** | Portfolio Demo | Jeremy Gracey | March 2026

An AI agent that watches medical procedure videos using Meta's V-JEPA 2 video understanding model, then produces structured educational content: procedure breakdowns, teaching narration, quiz questions, safety checklists, and key moment highlights.

## What is V-JEPA 2?

V-JEPA 2 (Video Joint Embedding Predictive Architecture 2) is Meta's self-supervised video model, released June 2025. It was pre-trained on over 1 million hours of internet video and achieves state-of-the-art results on video understanding benchmarks.

Unlike contrastive learning approaches, V-JEPA 2 predicts in **latent space** rather than pixel space. The encoder processes visible video patches through a Vision Transformer, while the predictor learns to predict masked patches' representations.

### Model Variants

| Model | Parameters | Resolution | Use Case |
|-------|-----------|------------|----------|
| `vjepa2-vitl-fpc64-256` | 326M | 256px | Prototyping (fast) |
| `vjepa2-vitg-fpc64-384` | 1.03B | 384px | Production quality |
| `vjepa2-vitg-fpc64-384-ssv2` | 1.13B | 384px | Action classification |

## Pipeline

```
Video Input -> Frame Sampling -> V-JEPA 2 Encoder -> Segmentation -> LLM Reasoning -> EducationPackage
  (MP4)        (2 fps)           (feature vectors)   (step boundaries)  (content gen)    (JSON + MD)
```

## Quick Start

```bash
# Activate the environment
cd ~/GitHub/healthcare-vjepa2-agent
source .venv/bin/activate

# Verify setup
python verify_env.py

# Run the quick integration test
python -m scripts.quick_test

# Run the full pipeline on a video
python -m src.pipeline data/sample_videos/bowling.mp4
```

## Project Structure

```
healthcare-vjepa2-agent/
  src/
    models.py      - Pydantic data models (ProcedureStep, QuizQuestion, etc.)
    ingest.py      - Video loading, frame sampling, chunking
    encoder.py     - V-JEPA 2 model loading and feature extraction
    segmenter.py   - Procedure step detection and temporal boundaries
    generator.py   - LLM integration, prompt templates, content generation
    pipeline.py    - End-to-end orchestration: video in, EducationPackage out
  scripts/
    quick_test.py          - First integration test
    original_comparison.py - Meta's original demo (CUDA-only reference)
  tests/                   - Unit and integration tests
  notebooks/               - Exploration and development notebooks
  docs/                    - Architecture and Apple Silicon notes
  data/sample_videos/      - Test videos (not committed)
```

## Apple Silicon Notes

This project runs on Apple Silicon (M3 Ultra) using PyTorch MPS backend.
Key adaptations from the official Meta repo:

- **No xformers**: Uses SDPA (Scaled Dot-Product Attention) instead
- **No decord**: Uses torchcodec for video decoding (macOS compatible)
- **float32**: MPS works best with float32 (not float16)
- **Environment variable**: Set `PYTORCH_ENABLE_MPS_FALLBACK=1` if any ops fail

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Video Model | V-JEPA 2 (ViT-L/G) |
| Framework | PyTorch + HF Transformers |
| Video Decoding | torchcodec |
| Data Models | Pydantic v2 |
| Python | 3.12 |

## License

MIT (project code). V-JEPA 2 model weights are subject to Meta's license terms.
