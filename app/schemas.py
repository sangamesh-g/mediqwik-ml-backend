from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import Annotated

Ingredient = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]

class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    symptoms: str = Field(min_length=1, max_length=4000)
    age: int | None = Field(default=None, ge=0, le=125)
    intensity: Literal["mild", "moderate", "severe"] | None = None
    duration_hours: float | None = Field(default=None, ge=0, le=876000)
    onset: Literal["sudden", "gradual"] | None = None
    allergies: list[Ingredient] | None = Field(default=None, max_length=50)
    medications: list[Ingredient] | None = Field(default=None, max_length=50)
    history: list[Ingredient] | None = Field(default=None, max_length=50)
    pregnancy: Literal["yes", "no", "not_applicable", "unknown"] | None = None
    top_k: int = Field(default=3, ge=1, le=5)

class RankedCondition(BaseModel):
    label: str
    model_score: float

class Assessment(BaseModel):
    routing: Literal["emergency", "urgent", "undetermined"]
    reasons: list[str]
    instruction: str
    conditions: list[RankedCondition] = Field(default_factory=list)
    ranking_status: Literal["not_run", "abstained", "ranked"] = "not_run"
    ranking_explanation: str | None = None
    research_scores: list[RankedCondition] | None = None
    context: dict[str, str | float | None] = Field(default_factory=dict)
    medication_output: Literal["disabled"] = "disabled"

class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first: Ingredient
    second: Ingredient

class Interaction(BaseModel):
    status: Literal["found", "unknown", "duplicate_ingredient"]
    severity_labels: list[str] = Field(default_factory=list)
