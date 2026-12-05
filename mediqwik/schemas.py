"""Patient input and typed public response contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import TypedDict

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Severity = Annotated[int, Field(ge=0, le=10)]
Days = Annotated[float, Field(ge=0, le=36525, allow_inf_nan=False)]
Onset = Literal["sudden", "gradual", "unknown"]


class Symptom(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    severity: Severity | None = None
    duration_days: Days | None = None
    onset: Onset | None = None


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symptom_text: str = Field(default="", max_length=24000)
    symptoms: list[Symptom] = Field(default_factory=list, max_length=100)
    severity: Severity | None = None
    duration_days: Days | None = None
    age: int | None = Field(default=None, ge=0, le=130)
    sex: Literal["female", "male", "intersex", "other", "unknown"] | None = None
    progression: Literal["stable", "worsening", "improving", "persistent", "unknown"] | None = None
    existing_conditions: list[Name] = Field(default_factory=list, max_length=100)
    reviewed_disease_candidates: list[Name] = Field(default_factory=list, max_length=30)
    current_medications: list[Name] = Field(default_factory=list, max_length=50)
    proposed_medications: list[Name] = Field(default_factory=list, max_length=30)
    allergies: list[Name] = Field(default_factory=list, max_length=50)
    pregnant: bool | None = None
    kidney_condition: bool | None = None
    liver_condition: bool | None = None
    heavy_alcohol_use: bool | None = None
    pain_reliever_reaction: bool | None = None
    perioperative_heart_surgery: bool | None = None
    stomach_bleeding_risk: bool | None = None
    top_k: int = Field(default=5, ge=1, le=30)


class Urgency(BaseModel):
    level: Literal["emergency", "urgent_clinical_evaluation", "clinical_evaluation",
                   "low_urgency", "insufficient_information"]
    hospital_referral: bool | None = None
    reason: str
    red_flags: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class SymptomEvidence(TypedDict):
    name: str
    surface: str
    assertion: Literal["present", "negated", "uncertain"]
    temporality: Literal["current", "historical"]
    experiencer: Literal["patient", "family"]
    duration: str | None
    duration_days: float | None
    severity: str | int | None
    onset: str | None
    progression: str | None
    locations: list[str]
    source: Literal["text", "structured"]


class SymptomGroup(TypedDict):
    text: str
    symptom_indices: list[int]


class Extraction(BaseModel):
    extracted_symptoms: list[SymptomEvidence]
    symptom_groups: list[SymptomGroup]
    conflicts: list[str]
    reported_context: dict[str, list[str]]


class ScoredCandidate(BaseModel):
    name: str
    cosine_similarity: float = Field(ge=-1, le=1)


class PatientResult(BaseModel):
    message: str | None = None
    diseases: list[ScoredCandidate] | None = None
    medicines_for_professional_review: list[ScoredCandidate] | None = None
    medication_alerts: list[dict] | None = None
