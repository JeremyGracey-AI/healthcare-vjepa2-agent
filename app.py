"""Healthcare AI Education Agent — Gradio Demo Application.

Upload a medical procedure video and get an AI-generated education package:
procedure breakdown, teaching narration, quiz questions, and safety notes.

Powered by Meta's V-JEPA 2 video understanding + Claude AI.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import gradio as gr

from src.encoder import load_model, extract_features_from_chunks, get_device
from src.generator import build_education_package, generate_step_labels_with_llm
from src.ingest import chunk_frames, get_video_metadata, load_video_frames
from src.models import EducationPackage
from src.segmenter import (
    build_procedure_steps,
    compute_similarity_timeline,
    compute_step_confidences,
    detect_boundaries,
)

# Cache the model globally so it's loaded once
_model_cache: dict = {}


def get_cached_model(variant: str = "fast"):
    if variant not in _model_cache:
        model, processor = load_model(variant=variant)
        _model_cache[variant] = (model, processor)
    return _model_cache[variant]


def analyze_video(video_path: str, progress=gr.Progress()) -> tuple:
    """Main analysis function called by the Gradio interface."""
    if not video_path:
        return "", "", "", "", ""

    path = Path(video_path)
    progress(0.05, desc="Extracting metadata...")
    metadata = get_video_metadata(path)

    progress(0.15, desc="Loading video frames...")
    frames = load_video_frames(path, target_fps=2.0)

    progress(0.25, desc="Chunking video...")
    chunks = chunk_frames(frames, chunk_size=16, overlap=4)
    chunk_duration = 16 / 2.0

    progress(0.35, desc="Loading V-JEPA 2 model...")
    model, processor = get_cached_model("fast")

    progress(0.45, desc="Extracting V-JEPA 2 features...")
    features = extract_features_from_chunks(model, processor, chunks)

    progress(0.65, desc="Detecting procedure steps...")
    similarities = compute_similarity_timeline(features, chunk_duration)
    boundaries = detect_boundaries(similarities)
    confidences = compute_step_confidences(similarities, boundaries)

    # Try LLM labeling
    labels, descriptions = None, None
    progress(0.75, desc="Generating labels with Claude...")
    try:
        labels, descriptions = generate_step_labels_with_llm(
            metadata, boundaries, len(chunks), chunk_duration
        )
    except Exception:
        pass

    steps = build_procedure_steps(
        boundaries, len(chunks), chunk_duration,
        labels=labels, descriptions=descriptions, confidences=confidences,
    )

    progress(0.85, desc="Generating educational content...")
    use_llm = os.environ.get("ANTHROPIC_API_KEY") is not None
    package = build_education_package(metadata, steps, use_llm=use_llm)

    progress(1.0, desc="Done!")

    # Format outputs
    overview_md = format_overview(package)
    steps_md = format_steps(package)
    narration_md = format_narration(package)
    quiz_md = format_quiz(package)
    safety_md = format_safety(package)

    return overview_md, steps_md, narration_md, quiz_md, safety_md


def format_overview(pkg: EducationPackage) -> str:
    """Format the overview/summary tab."""
    v = pkg.video
    lines = [
        "## Video Analysis Complete",
        "",
        f"**File:** {v.filename}",
        f"**Duration:** {v.duration_seconds:.1f} seconds",
        f"**Resolution:** {v.resolution[0]}x{v.resolution[1]}",
        f"**FPS:** {v.fps:.0f}",
        "",
        "### Summary",
        f"- **{len(pkg.steps)}** procedure steps detected",
        f"- **{len(pkg.quiz)}** quiz questions generated",
        f"- **{len(pkg.safety_notes)}** safety observations",
        f"- **{len(pkg.key_moments)}** key moments highlighted",
    ]
    return "\n".join(lines)


def format_steps(pkg: EducationPackage) -> str:
    """Format the procedure steps as a timeline."""
    lines = ["## Procedure Breakdown", ""]
    for step in pkg.steps:
        conf_bar = "🟢" if step.confidence > 0.7 else "🟡" if step.confidence > 0.5 else "🔴"
        lines.extend([
            f"### Step {step.step_number}: {step.label}",
            f"⏱️ **{step.start_time:.0f}s — {step.end_time:.0f}s** &nbsp; {conf_bar} Confidence: {step.confidence:.0%}",
            "",
            step.description,
            "",
            "---",
            "",
        ])
    return "\n".join(lines)


def format_narration(pkg: EducationPackage) -> str:
    """Format the teaching narration."""
    return f"## Teaching Narration\n\n{pkg.narration}"


def format_quiz(pkg: EducationPackage) -> str:
    """Format quiz questions with answer reveals."""
    lines = ["## Knowledge Check", ""]
    for i, q in enumerate(pkg.quiz, 1):
        lines.append(f"### Question {i}")
        lines.append(f"📍 *Related to video at {q.video_timestamp:.0f}s*")
        lines.append("")
        lines.append(f"**{q.question}**")
        lines.append("")
        letters = ["A", "B", "C", "D"]
        for j, opt in enumerate(q.options):
            marker = "✅" if j == q.correct_index else "⬜"
            lines.append(f"{marker} **{letters[j]}.** {opt}")
        lines.append("")
        lines.append(f"<details><summary>💡 Show explanation</summary>")
        lines.append(f"\n{q.explanation}\n")
        lines.append(f"</details>")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def format_safety(pkg: EducationPackage) -> str:
    """Format safety notes with severity badges."""
    severity_icons = {
        "critical": "🔴 CRITICAL",
        "warning": "🟡 WARNING",
        "info": "🔵 INFO",
    }
    lines = ["## Safety Review", ""]
    for note in pkg.safety_notes:
        icon = severity_icons.get(note.severity, "⚪")
        lines.extend([
            f"### {icon}",
            f"⏱️ *at {note.timestamp:.0f}s*",
            "",
            note.description,
            "",
            "---",
            "",
        ])
    return "\n".join(lines)


# --- Build the Gradio Interface ---

TITLE = "🏥 Healthcare AI Education Agent"
DESCRIPTION = """
**Powered by V-JEPA 2 + Claude AI**

Upload a medical procedure video and get an AI-generated education package:
1. **Procedure Breakdown** — Automatic segmentation into labeled steps with timestamps
2. **Teaching Narration** — LLM-generated explanations of what's happening and why
3. **Quiz Questions** — Multiple-choice questions tied to video moments
4. **Safety Review** — Extracted precautions and protocol compliance notes

*Built with Meta's V-JEPA 2 (ViT-L, 326M params) for video understanding and
Anthropic's Claude for medical content generation. Running on Apple Silicon MPS.*
"""

CSS = """
.gradio-container { max-width: 1200px !important; }
.tab-content { min-height: 400px; }
"""

with gr.Blocks(title="Healthcare AI Education Agent") as demo:
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Upload Procedure Video", height=350)
            analyze_btn = gr.Button("🔬 Analyze Video", variant="primary", size="lg")

            gr.Markdown("### Sample Videos")
            gr.Markdown("Try with the included test videos in `data/sample_videos/`")

        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("📋 Overview"):
                    overview_output = gr.Markdown(label="Overview")
                with gr.Tab("🔢 Steps"):
                    steps_output = gr.Markdown(label="Procedure Steps")
                with gr.Tab("📖 Narration"):
                    narration_output = gr.Markdown(label="Teaching Narration")
                with gr.Tab("❓ Quiz"):
                    quiz_output = gr.Markdown(label="Quiz Questions")
                with gr.Tab("⚠️ Safety"):
                    safety_output = gr.Markdown(label="Safety Notes")

    analyze_btn.click(
        fn=analyze_video,
        inputs=[video_input],
        outputs=[overview_output, steps_output, narration_output, quiz_output, safety_output],
    )

    gr.Markdown("---")
    gr.Markdown(
        "*Healthcare AI Education Agent — Portfolio Demo by Jeremy Gracey | "
        "V-JEPA 2 (Meta) + Claude (Anthropic) | March 2026*"
    )


if __name__ == "__main__":
    demo.launch(share=False, css=CSS, theme=gr.themes.Soft())
