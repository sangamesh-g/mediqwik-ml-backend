"""MEDIQWIK local research API."""
from contextlib import asynccontextmanager, closing
from typing import Annotated, Literal

import sqlite3
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from predictor import DDX, ROOT, load_models, mentions, normalize, profile, ranked
from safety import assess_candidate, assess_severity, regimen_interactions

DATABASE = ROOT / "data" / "medication_safety.sqlite"
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
ItemList = Annotated[list[ShortText], Field(max_length=15)]


class Symptom(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: ShortText
    severity: int | None = Field(default=None, ge=0, le=10)
    duration_days: float | None = Field(default=None, ge=0, le=36500)
    onset: Literal["sudden", "gradual"] | None = None


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")

    symptom_text: str | None = Field(default=None, max_length=1200)
    symptoms: list[Symptom] = Field(default_factory=list, max_length=20)
    severity: int | None = Field(default=None, ge=0, le=10)
    duration_days: float | None = Field(default=None, ge=0, le=36500)
    age: int | None = Field(default=None, ge=0, le=120)
    sex: Literal["female", "male", "other", "unknown"] | None = None
    progression: Literal["improving", "stable", "worsening", "rapidly_worsening"] | None = None
    existing_conditions: ItemList | None = None
    current_medications: ItemList | None = None
    proposed_medications: ItemList | None = None
    allergies: ItemList | None = None
    pregnant: bool | None = None
    kidney_condition: bool | None = None
    liver_condition: bool | None = None
    heavy_alcohol_use: bool | None = None
    pain_reliever_reaction: bool | None = None
    perioperative_heart_surgery: bool | None = None
    stomach_bleeding_risk: bool | None = None
    top_k: int = Field(default=5, ge=1, le=5)


def connect():
    return sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)


@asynccontextmanager
async def lifespan(app):
    app.state.models = load_models()
    with closing(connect()) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise RuntimeError("Unexpected medication safety database version.")
    yield


app = FastAPI(title="MEDIQWIK Research Prototype", lifespan=lifespan)

SAFETY_FIELDS = (
    "age", "existing_conditions", "current_medications", "allergies", "pregnant",
    "kidney_condition", "liver_condition", "heavy_alcohol_use",
)
NAPROXEN_FIELDS = ("pain_reliever_reaction", "perioperative_heart_surgery", "stomach_bleeding_risk")
QUESTIONS = {
    "age": "What is the patient's age?",
    "existing_conditions": "What ongoing medical conditions does the patient have? Enter an empty list if none.",
    "current_medications": "What prescription medicines, OTC products and supplements are in use? Enter an empty list if none.",
    "allergies": "Are there any known medicine or ingredient allergies? Enter an empty list if none.",
    "pregnant": "Is the patient pregnant?",
    "kidney_condition": "Does the patient have a kidney condition?",
    "liver_condition": "Does the patient have a liver condition?",
    "heavy_alcohol_use": "Does the patient usually drink three or more alcoholic drinks daily?",
    "symptoms": "Which symptoms are present? Describe the main complaint in plain words.",
    "structured_symptoms": "Which symptoms should be confirmed? Add each one to the symptoms list.",
    "severity": "How intense are the symptoms on a scale of zero to ten?",
    "duration_days": "How long has each symptom been present?",
    "progression": "Are the symptoms improving, stable, worsening or rapidly worsening?",
    "pain_reliever_reaction": "Has the patient ever had an allergic reaction to a pain reliever or fever reducer?",
    "perioperative_heart_surgery": "Is the patient about to have heart surgery or recovering from it?",
    "stomach_bleeding_risk": "Does the patient have a history of stomach ulcers or a known bleeding risk?",
}


def extract(patient, vocabulary):
    observed = mentions(patient.symptom_text or "", vocabulary)
    for symptom in patient.symptoms:
        name = normalize(symptom.name)
        if name in vocabulary:
            observed[name] = vocabulary[name]
    return observed


@app.post("/predict")
def predict(patient: Patient, request: Request):
    severity = assess_severity(patient)
    disease = request.app.state.models["disease"]
    medicine = request.app.state.models["medicine"]
    safety_missing = [field for field in SAFETY_FIELDS if getattr(patient, field) is None]
    d_observed = extract(patient, disease.get("vocabulary", DDX))
    rfv = extract(patient, medicine["vocabulary"])
    usable = {code for code in rfv.values() if str(code) in medicine["encoder"].vocabulary_}
    missing = ([] if d_observed or usable else ["symptoms"]) + severity.get("missing_information", [])
    if usable:
        missing.extend(safety_missing)
    result = dict(status="completed", severity=severity, disease_predictions=[],
                  medicine_predictions=[], medicines_for_review=[], rejected_medicines=[],
                  drug_interactions=[], follow_up_questions=[], missing_information=[],
                  warnings=["Research output. Clinical suitability requires professional assessment."])
    if d_observed and severity["level"] != "emergency":
        features = profile(d_observed.values(), patient.age, patient.sex)
        result["disease_predictions"] = ranked(disease, features, patient.top_k, "disease")
        result["matched_disease_model_symptoms"] = sorted(d_observed)
        result["warnings"].append(
            "Disease confidence reflects held-out patterns from an augmented symptom dataset."
            if disease.get("dataset") else
            "Disease confidence comes from a synthetic closed-set benchmark."
        )
        if len(set(d_observed.values())) < 2 or result["disease_predictions"][0]["confidence"] < .2:
            result["warnings"].append("Limited evidence for the disease ranking.")
    elif severity["level"] != "emergency":
        result["warnings"].append("No supported disease-model symptoms were recognized.")
    with closing(connect()) as db:
        regimen = list(dict.fromkeys((patient.current_medications or []) +
                                     (patient.proposed_medications or [])))
        interactions = regimen_interactions(db,regimen)
        if severity["hospital_referral"]:
            result["warnings"].append("Medication ranking was suppressed for urgent referral.")
        elif usable:
            personal = medicine["personalized"]
            features = profile(usable, patient.age if personal else None, patient.sex if personal else None)
            screening_symptoms = set(rfv) | set(extract(patient, DDX))
            for row in ranked(medicine,features,max(patient.top_k, 8),"code"):
                row["medicine"] = medicine["names"][row["code"]]
                row, evidence = assess_candidate(db,row,patient,screening_symptoms,
                                                 safety_missing,severity)
                if severity["level"] == "low_apparent_urgency" and row.get("indication") and (
                        row.get("ingredients") == ("naproxen",)
                        and row["safety_status"] == "insufficient_information"):
                    missing.extend(field for field in NAPROXEN_FIELDS if getattr(patient, field) is None)
                interactions.extend(evidence)
                status = row["safety_status"]
                if status == "passes_available_checks":
                    row["model_rank"] = row["rank"]
                    row["rank"] = len(result["medicine_predictions"]) + 1
                    if row["rank"] <= patient.top_k:
                        result["medicine_predictions"].append(row)
                elif status == "rejected":
                    result["rejected_medicines"].append(row)
                else:
                    result["medicines_for_review"].append(row)
            result["warnings"].append("Medicine confidence estimates historical ED discharge recording.")
        else:
            result["warnings"].append("No supported visit complaint was recognized for medicine ranking.")
    result["status"] = "referral" if severity["hospital_referral"] else (
        "completed" if result["disease_predictions"] or usable else "needs_follow_up")
    if not severity["hospital_referral"]:
        result["missing_information"] = list(dict.fromkeys(missing))
        result["follow_up_questions"] = [QUESTIONS[field] for field in result["missing_information"]]
    if not result["medicine_predictions"] and not severity["hospital_referral"]:
        result["warnings"].append("The medication screen abstained from returning eligible options.")
    if result["medicine_predictions"]:
        result["warnings"].append("Eligible entries are individual research options. Combining them requires review.")
    order = {"known_interaction": 0, "duplicate_ingredient": 0, "unknown": 1,
             "no_documented_interaction": 2}
    unique = {repr(record): record for record in interactions}
    ordered = sorted(unique.values(), key=lambda record: order[record["status"]])
    result["drug_interactions"] = ordered[:35]
    if len(ordered) > 35:
        result["warnings"].append("Interaction details were truncated after 35 records.")
    return result

