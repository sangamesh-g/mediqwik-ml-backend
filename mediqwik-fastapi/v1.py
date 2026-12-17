"""Compatibility routes for the original Mediqwik API contract."""
import json
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from shared.model import ENCODER_NAME, ENCODER_REVISION
from shared.paths import ARTIFACTS, DATA

router = APIRouter(tags=['Original API'])


class PrototypeClassifier:
    def __init__(self, labels, prototypes):
        self.labels = labels
        self.prototypes = prototypes

    def scores(self, embeddings):
        return np.einsum('bd,lpd->blp', embeddings, self.prototypes).max(axis=-1)

    def rank(self, embeddings):
        scores = self.scores(embeddings)
        order = np.argsort(-scores, axis=1, kind='stable')
        return [[(str(self.labels[index]), float(row[index])) for index in indices]
                for row, indices in zip(scores, order)]

    @classmethod
    def load(cls, filename='prototypes.npz'):
        with np.load(ARTIFACTS / filename, allow_pickle=False) as artifact:
            if artifact['encoder_revision'].item() != ENCODER_REVISION:
                raise ValueError('The classifier was trained with a different encoder revision')
            return cls(artifact['labels'], artifact['prototypes'])


WARNING_SECTIONS = (
    'do_not_use', 'ask_doctor', 'ask_doctor_or_pharmacist', 'warnings',
    'pregnancy_or_breast_feeding', 'drug_interactions', 'contraindications',
)


class MedicineLookup:
    def __init__(self, encoder):
        path = DATA / 'otc_lookup_catalog.json'
        self.records = json.loads(path.read_text(encoding='utf-8'))
        self.uses = encoder.embed([' '.join(row['indications_and_usage']) for row in self.records])
        self.warnings = [
            [(section, passage) for section in WARNING_SECTIONS for passage in row.get(section, [])]
            for row in self.records
        ]
        self.warning_vectors = [encoder.embed([text for _, text in warnings]) for warnings in self.warnings]

    def rank(self, symptom_vector, history_vectors, limit):
        scores = self.uses @ symptom_vector
        results = []
        for index in np.argsort(-scores, kind='stable')[:limit]:
            row = self.records[index]
            warnings = self.warnings[index]
            matches = {}
            for vector in history_vectors:
                match_scores = self.warning_vectors[index] @ vector
                best = int(match_scores.argmax())
                section, text = warnings[best]
                score = max(float(match_scores[best]), matches.get((section, text), -1.0))
                matches[section, text] = score
            results.append({
                'medicine': row['product'], 'confidence': float(scores[index]), 'label_url': row['label_url'],
                'warnings': [{'section': section, 'text': text} for section, text in warnings],
                'history_warning_matches': [{'section': section, 'text': text, 'confidence': score}
                                            for (section, text), score in matches.items()],
            })
        return results


def load_legacy_state(encoder):
    return SimpleNamespace(
        encoder=encoder,
        model=PrototypeClassifier.load(),
        urgency=PrototypeClassifier.load('urgency_prototypes.npz'),
        medicines=MedicineLookup(encoder),
    )


class PredictionInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    symptoms: str = Field(min_length=1, max_length=2000, examples=[
        "Burning when urinating, frequent urge and lower abdominal pressure."
    ])
    top_k: int = Field(default=3, ge=1, le=22)


class Condition(BaseModel):
    condition: str
    cosine_similarity: float


class Prediction(BaseModel):
    predictions: list[Condition]


class AssessmentInput(PredictionInput):
    medical_history: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=10, examples=[['diabetes', 'heart disease']],
    )
    medicine_limit: int = Field(default=3, ge=1, le=4)


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/conditions")
def conditions(request: Request):
    model = request.app.state.legacy.model
    return {"conditions": model.labels.tolist(), "encoder": ENCODER_NAME,
            "prototypes_per_condition": model.prototypes.shape[1]}


@router.post("/predict", response_model=Prediction)
def predict(payload: PredictionInput, request: Request):
    embeddings = request.app.state.legacy.encoder.embed([payload.symptoms])
    ranked = request.app.state.legacy.model.rank(embeddings)[0]
    return Prediction(predictions=[Condition(condition=label, cosine_similarity=score)
                                   for label, score in ranked[:payload.top_k]])


@router.post("/assess")
def assess(payload: AssessmentInput, request: Request):
    state = request.app.state.legacy
    symptoms = state.encoder.embed([payload.symptoms])
    history = state.encoder.embed(payload.medical_history) if payload.medical_history else []
    diseases = state.model.rank(symptoms)[0][:payload.top_k]
    urgency, score = state.urgency.rank(symptoms)[0][0]
    return {
        'confidence_type': 'uncalibrated_cosine_similarity',
        'disease_matches': [{'condition': label, 'confidence': value} for label, value in diseases],
        'medicines': state.medicines.rank(symptoms[0], history, payload.medicine_limit),
        'severity_warning': {
            'predicted_urgency': urgency,
            'confidence': score,
            'warning': 'Experimental urgency estimate. Do not use it to decide when to seek medical care.',
        },
    }
