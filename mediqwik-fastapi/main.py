from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from medicine import MedicineLookup
from model import ENCODER_NAME, PrototypeClassifier, SentenceEncoder


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.encoder = SentenceEncoder()
    app.state.model = PrototypeClassifier.load()
    app.state.urgency = PrototypeClassifier.load('urgency_prototypes.npz')
    app.state.medicines = MedicineLookup(app.state.encoder)
    yield


app = FastAPI(
    title="Mediqwik Symptom Ranking",
    description="Experimental ranking across the benchmark's supported conditions. "
                "Cosine similarity scores are model scores, not diagnostic probabilities.",
    version="2.1.0",
    lifespan=lifespan,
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


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/conditions")
def conditions(request: Request):
    model = request.app.state.model
    return {"conditions": model.labels.tolist(), "encoder": ENCODER_NAME,
            "prototypes_per_condition": model.prototypes.shape[1]}


@app.post("/predict", response_model=Prediction)
def predict(payload: PredictionInput, request: Request):
    embeddings = request.app.state.encoder.embed([payload.symptoms])
    ranked = request.app.state.model.rank(embeddings)[0]
    return Prediction(predictions=[Condition(condition=label, cosine_similarity=score)
                                   for label, score in ranked[:payload.top_k]])


@app.post("/assess")
def assess(payload: AssessmentInput, request: Request):
    state = request.app.state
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
