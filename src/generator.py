"""LLM integration for content generation.

Takes V-JEPA 2 features and procedure steps, then generates
educational content: narration, quiz questions, and safety notes.

Uses the Claude API (Anthropic) for high-quality medical content.
Falls back to template-based generation if API is unavailable.
"""

from __future__ import annotations

import json
import os
import re

from src.models import (
    EducationPackage,
    KeyMoment,
    ProcedureStep,
    QuizQuestion,
    SafetyNote,
    VideoMetadata,
)


def _get_claude_client():
    """Get Anthropic client if API key is available."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    except ImportError:
        return None


def _call_claude(prompt: str, system: str = "") -> str:
    """Call Claude API and return the response text."""
    client = _get_claude_client()
    if client is None:
        raise RuntimeError("ANTHROPIC_API_KEY not set or anthropic not installed")

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def _parse_json_response(text: str) -> dict:
    """Parse JSON from Claude response, stripping markdown fences if present."""
    # Strip markdown code fences
    cleaned = re.sub(r"```(?:json)?\s*", "", text).strip()
    cleaned = cleaned.rstrip("`").strip()
    return json.loads(cleaned)


# --- Prompt Templates ---

STEP_LABEL_SYSTEM = """You are a medical education expert analyzing procedure videos.
Given timing information about detected visual transitions in a video,
generate appropriate step labels and descriptions for each segment.
Be specific and use clinical terminology where appropriate.
Always respond with valid JSON only, no markdown formatting."""

STEP_LABEL_PROMPT = """A {duration:.0f}-second medical/procedure video "{filename}" has been
analyzed by a video understanding AI. It detected {num_steps} visual transitions
at these timestamps:

{step_times}

For each segment, provide a label (short, 2-5 words) and description
(1-2 sentences explaining what likely happens in this segment).

Respond with a JSON object:
{{"steps": [{{"label": "...", "description": "..."}}]}}"""

NARRATION_SYSTEM = """You are a medical education expert creating teaching narration.
Write clear, educational content suitable for medical students.
Include clinical reasoning. Always respond with plain text, no JSON."""

NARRATION_PROMPT = """Create a teaching narration for a medical procedure video.
The video is {duration:.0f} seconds long and contains these steps:

{steps}

Write a warm, instructive narration explaining what happens at each step
and why it matters clinically. Reference timestamps so students can follow along."""

QUIZ_SYSTEM = """You are a medical education expert creating assessment questions.
Generate multiple-choice questions that test procedural understanding.
Always respond with valid JSON only, no markdown formatting."""

QUIZ_PROMPT = """Based on these procedure steps from a medical video:

{steps}

Generate {num_questions} multiple-choice quiz questions. Each must have:
- A clear question
- Exactly 4 options
- The correct answer index (0-3)
- A brief explanation
- The relevant video timestamp

Respond as JSON: {{"questions": [{{"question": "...", "options": ["A","B","C","D"], "correct_index": 0, "explanation": "...", "video_timestamp": 0.0}}]}}"""

SAFETY_SYSTEM = """You are a clinical safety reviewer analyzing medical procedures.
Identify safety observations, precautions, and protocol compliance notes.
Always respond with valid JSON only, no markdown formatting."""

SAFETY_PROMPT = """Review these procedure steps for safety considerations:

{steps}

Identify 3-5 safety notes. Each must have:
- severity: "critical", "warning", or "info"
- description: clear safety observation
- timestamp: relevant moment in seconds

Respond as JSON: {{"notes": [{{"severity": "warning", "description": "...", "timestamp": 0.0}}]}}"""


def format_steps_for_prompt(steps: list[ProcedureStep]) -> str:
    """Format procedure steps as text for LLM prompts."""
    lines = []
    for step in steps:
        lines.append(
            f"Step {step.step_number}: {step.label} "
            f"({step.start_time:.1f}s - {step.end_time:.1f}s) — "
            f"{step.description}"
        )
    return "\n".join(lines)


def generate_step_labels_with_llm(
    metadata: VideoMetadata,
    boundaries: list[int],
    total_chunks: int,
    chunk_duration: float,
) -> tuple[list[str], list[str]]:
    """Use Claude to generate meaningful step labels and descriptions."""
    step_times = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else total_chunks
        step_times.append(f"  Segment {i+1}: {start * chunk_duration:.0f}s - {end * chunk_duration:.0f}s")

    prompt = STEP_LABEL_PROMPT.format(
        duration=metadata.duration_seconds,
        filename=metadata.filename,
        num_steps=len(boundaries),
        step_times="\n".join(step_times),
    )

    response = _call_claude(prompt, system=STEP_LABEL_SYSTEM)
    data = _parse_json_response(response)

    labels = [s["label"] for s in data["steps"]]
    descriptions = [s["description"] for s in data["steps"]]
    return labels, descriptions


def generate_narration(steps: list[ProcedureStep], use_llm: bool = True) -> str:
    """Generate teaching narration from procedure steps."""
    if use_llm:
        try:
            prompt = NARRATION_PROMPT.format(
                duration=steps[-1].end_time if steps else 0,
                steps=format_steps_for_prompt(steps),
            )
            return _call_claude(prompt, system=NARRATION_SYSTEM)
        except Exception:
            pass

    # Template fallback
    parts = []
    for step in steps:
        parts.append(
            f"At {step.start_time:.0f} seconds, we observe {step.label}. "
            f"{step.description}"
        )
    return "\n\n".join(parts)


def generate_quiz(
    steps: list[ProcedureStep],
    num_questions: int = 5,
    use_llm: bool = True,
) -> list[QuizQuestion]:
    """Generate quiz questions from procedure steps."""
    num_questions = min(num_questions, len(steps))

    if use_llm:
        try:
            prompt = QUIZ_PROMPT.format(
                steps=format_steps_for_prompt(steps),
                num_questions=num_questions,
            )
            response = _call_claude(prompt, system=QUIZ_SYSTEM)
            data = _parse_json_response(response)
            return [QuizQuestion(**q) for q in data["questions"]]
        except Exception:
            pass

    # Template fallback
    questions = []
    for i, step in enumerate(steps[:num_questions]):
        questions.append(QuizQuestion(
            question=f"What occurs during the '{step.label}' phase of the procedure?",
            options=[
                step.description,
                "This step is not part of the procedure",
                "Patient monitoring only",
                "Equipment sterilization",
            ],
            correct_index=0,
            explanation=f"During {step.label}, {step.description.lower()}",
            video_timestamp=step.start_time,
        ))
    return questions


def generate_safety_notes(
    steps: list[ProcedureStep],
    use_llm: bool = True,
) -> list[SafetyNote]:
    """Extract safety observations from procedure steps."""
    if use_llm:
        try:
            prompt = SAFETY_PROMPT.format(steps=format_steps_for_prompt(steps))
            response = _call_claude(prompt, system=SAFETY_SYSTEM)
            data = _parse_json_response(response)
            return [SafetyNote(**n) for n in data["notes"]]
        except Exception:
            pass

    # Template fallback
    return [
        SafetyNote(
            severity="info",
            description="Ensure sterile technique is maintained throughout the procedure",
            timestamp=steps[0].start_time if steps else 0,
        ),
        SafetyNote(
            severity="warning",
            description="Verify patient identity and procedure site before beginning",
            timestamp=0,
        ),
    ]


def identify_key_moments(steps: list[ProcedureStep]) -> list[KeyMoment]:
    """Identify critical moments worth highlighting for quick review."""
    moments = []
    for step in steps:
        if step.confidence > 0.5:
            moments.append(KeyMoment(
                timestamp=step.start_time,
                label=step.label,
                description=f"Key procedural step: {step.description}",
            ))
    return moments


def build_education_package(
    video_metadata: VideoMetadata,
    steps: list[ProcedureStep],
    use_llm: bool = True,
) -> EducationPackage:
    """Assemble the complete educational package from all components."""
    return EducationPackage(
        video=video_metadata,
        steps=steps,
        narration=generate_narration(steps, use_llm=use_llm),
        quiz=generate_quiz(steps, use_llm=use_llm),
        safety_notes=generate_safety_notes(steps, use_llm=use_llm),
        key_moments=identify_key_moments(steps),
    )
