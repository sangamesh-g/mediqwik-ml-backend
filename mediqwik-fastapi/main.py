from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from model import ENCODER_NAME, PrototypeClassifier, SentenceEncoder


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.encoder = SentenceEncoder()
    app.state.model = PrototypeClassifier.load()
    yield


app = FastAPI(
    title="Mediqwik Symptom Ranking",
    description="Experimental ranking across the benchmark's supported conditions. "
                "Cosine similarity scores are model scores, not diagnostic probabilities.",
    version="2.0.0",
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
