"""Canonical research data records. Diagnosis labels never enter retrieval text."""
from typing import Literal

from pydantic import BaseModel, Field


class Diagnosis(BaseModel):
    name: str
    code: str | None = None
    code_system: str | None = None
    source_weight: float | None = Field(default=None, ge=0, le=1)


class Observation(BaseModel):
    code: str | None = None
    description: str
    value: str | None = None
    status: Literal['present', 'absent', 'unknown', 'observed']
    is_history: bool = False


class Case(BaseModel):
    case_id: str
    group_id: str
    source: str
    revision: str
    split: Literal['train', 'validation', 'test']
    synthetic: bool | None = None
    diagnosis_verification: Literal['simulator_label', 'published_case_label', 'dataset_label', 'unknown']
    label_quality: str
    original_description: str | None = None
    presentation: str
    observations: list[Observation] = Field(default_factory=list)
    onset: str | None = None
    duration: str | None = None
    severity: str | None = None
    temporal_pattern: str | None = None
    age: int | None = Field(default=None, ge=0, le=130)
    sex: str | None = None
    medical_history: list[str] = Field(default_factory=list)
    exposure_history: list[str] = Field(default_factory=list)
    diagnosis: Diagnosis | None = None
    differential: list[Diagnosis] = Field(default_factory=list)
