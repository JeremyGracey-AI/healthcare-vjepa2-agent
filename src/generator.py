"""LLM integration for content generation.

Takes V-JEPA 2 features and procedure steps, then generates
educational content: narration, quiz questions, and safety notes.

For the portfolio demo, this uses the Claude API. Can be swapped
for local LLMs (Llama 3.1, Mistral 7B) for fully offline operation.
"""

from __future__ import annotations

from src.models import (
    EducationPackage,
    KeyMoment,
    ProcedureStep,
    QuizQuestion,
    SafetyNote,
    VideoMetadata,
)

# Prompt templates for each output type

NARRATION_PROMPT = """You are a medical education expert creating teaching narration
for a procedure video. Given the following procedure steps detected in the video,
write a clear, educational narration that explains what is happening at each step
and why it matters.

Procedure steps:
{steps}

Write the narration in a warm, instructive tone suitable for medical students.
Include clinical reasoning for each step."""

QUIZ_PROMPT = """You are a medical education expert. Based on the following procedure
steps from a medical video, generate {num_questions} multiple-choice quiz questions
that test comprehension of the procedure.

Procedure steps:
{steps}

For each question, provide:
- The question text
- Exactly 4 options (A, B, C, D)
- The index of the correct answer (0-3)
- A brief explanation of why the answer is correct
- The timestamp of the related video moment

Return as a JSON array of objects."""

SAFETY_PROMPT = """You are a clinical safety reviewer. Analyze the following procedure
steps and identify safety-critical observations, precautions, and protocol
compliance notes.

Procedure steps:
{steps}

For each safety note, provide:
- severity: "critical", "warning", or "info"
- description: clear safety observation
- timestamp: the relevant moment in seconds

Return as a JSON array of objects."""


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


def generate_narration(steps: list[ProcedureStep]) -> str:
    """Generate teaching narration from procedure steps.

    Placeholder: returns template narration. In production,
    calls the LLM API with NARRATION_PROMPT.
    """
    step_text = format_steps_for_prompt(steps)
    # TODO: Replace with actual LLM call
    narration_parts = []
    for step in steps:
        narration_parts.append(
            f"At {step.start_time:.0f} seconds, we observe {step.label}. "
            f"{step.description}"
        )
    return "\n\n".join(narration_parts)


def generate_quiz(
    steps: list[ProcedureStep],
    num_questions: int = 5,
) -> list[QuizQuestion]:
    """Generate quiz questions from procedure steps.

    Placeholder: returns template questions. In production,
    calls the LLM API with QUIZ_PROMPT.
    """
    # TODO: Replace with actual LLM call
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


def generate_safety_notes(steps: list[ProcedureStep]) -> list[SafetyNote]:
    """Extract safety observations from procedure steps.

    Placeholder: returns template notes. In production,
    calls the LLM API with SAFETY_PROMPT.
    """
    # TODO: Replace with actual LLM call
    notes = [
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
    return notes


def identify_key_moments(steps: list[ProcedureStep]) -> list[KeyMoment]:
    """Identify critical moments worth highlighting for quick review."""
    moments = []
    for step in steps:
        if step.confidence > 0.7:
            moments.append(KeyMoment(
                timestamp=step.start_time,
                label=step.label,
                description=f"Key procedural step: {step.description}",
            ))
    return moments


def build_education_package(
    video_metadata: VideoMetadata,
    steps: list[ProcedureStep],
) -> EducationPackage:
    """Assemble the complete educational package from all components."""
    return EducationPackage(
        video=video_metadata,
        steps=steps,
        narration=generate_narration(steps),
        quiz=generate_quiz(steps),
        safety_notes=generate_safety_notes(steps),
        key_moments=identify_key_moments(steps),
    )
