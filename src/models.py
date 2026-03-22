"""Pydantic data models for the Healthcare AI Education Agent.

All data flows through typed models with discriminated unions where appropriate.
No optional fields unless genuinely optional — every step has a timestamp,
every quiz has 4 options.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Literal


class ProcedureStep(BaseModel):
    """A single step in a medical procedure with timestamps."""

    step_number: int = Field(ge=1, description="Sequential step number")
    label: str = Field(min_length=1, description="Short label, e.g. 'Incision'")
    description: str = Field(description="Detailed description of the step")
    start_time: float = Field(ge=0, description="Start timestamp in seconds")
    end_time: float = Field(gt=0, description="End timestamp in seconds")
    confidence: float = Field(ge=0, le=1, description="Model confidence score")


class QuizQuestion(BaseModel):
    """A multiple-choice question tied to a specific video moment."""

    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3, description="Index of correct option")
    explanation: str
    video_timestamp: float = Field(ge=0, description="Related moment in seconds")


class SafetyNote(BaseModel):
    """A safety observation with severity level."""

    severity: Literal["critical", "warning", "info"]
    description: str
    timestamp: float = Field(ge=0, description="Relevant moment in seconds")


class KeyMoment(BaseModel):
    """A critical moment worth highlighting for quick review."""

    timestamp: float = Field(ge=0)
    label: str
    description: str


class VideoMetadata(BaseModel):
    """Metadata about the input video."""

    filename: str
    duration_seconds: float = Field(gt=0)
    resolution: tuple[int, int]
    fps: float = Field(gt=0)
    codec: str
    total_frames: int = Field(gt=0)


class EducationPackage(BaseModel):
    """Top-level output: everything the agent produces from a video."""

    video: VideoMetadata
    steps: list[ProcedureStep]
    narration: str = Field(description="Full teaching narration")
    quiz: list[QuizQuestion]
    safety_notes: list[SafetyNote]
    key_moments: list[KeyMoment]
