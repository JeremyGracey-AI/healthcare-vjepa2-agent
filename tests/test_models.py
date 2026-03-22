"""Tests for Pydantic data models."""

from src.models import (
    EducationPackage,
    KeyMoment,
    ProcedureStep,
    QuizQuestion,
    SafetyNote,
    VideoMetadata,
)


def test_procedure_step_valid():
    step = ProcedureStep(
        step_number=1,
        label="Incision",
        description="Initial incision made at the surgical site",
        start_time=0.0,
        end_time=32.0,
        confidence=0.92,
    )
    assert step.step_number == 1
    assert step.confidence == 0.92


def test_quiz_question_valid():
    q = QuizQuestion(
        question="What happens first?",
        options=["A", "B", "C", "D"],
        correct_index=0,
        explanation="A is correct because...",
        video_timestamp=10.0,
    )
    assert len(q.options) == 4


def test_safety_note_severity():
    note = SafetyNote(
        severity="critical",
        description="Maintain sterile field",
        timestamp=5.0,
    )
    assert note.severity == "critical"


def test_education_package_round_trip():
    pkg = EducationPackage(
        video=VideoMetadata(
            filename="test.mp4",
            duration_seconds=60.0,
            resolution=(1920, 1080),
            fps=30.0,
            codec="h264",
            total_frames=1800,
        ),
        steps=[
            ProcedureStep(
                step_number=1, label="Prep", description="Prepare site",
                start_time=0.0, end_time=20.0, confidence=0.9,
            ),
        ],
        narration="The procedure begins with site preparation.",
        quiz=[
            QuizQuestion(
                question="What is the first step?",
                options=["Prep", "Cut", "Stitch", "Clean"],
                correct_index=0,
                explanation="Prep comes first",
                video_timestamp=0.0,
            ),
        ],
        safety_notes=[
            SafetyNote(severity="warning", description="Verify ID", timestamp=0.0),
        ],
        key_moments=[
            KeyMoment(timestamp=0.0, label="Start", description="Procedure begins"),
        ],
    )

    # Round-trip through JSON
    data = pkg.model_dump()
    restored = EducationPackage(**data)
    assert restored.video.filename == "test.mp4"
    assert len(restored.steps) == 1
    assert len(restored.quiz) == 1
