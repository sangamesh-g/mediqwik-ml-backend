from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from model import MODEL_PROTOTYPES, train_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = train_model()
    yield


app = FastAPI(
    title="Mediqwik Symptom Ranking",
    description="Experimental ranking across the benchmark's supported conditions. "
                "Cosine similarity scores are model scores, not diagnostic probabilities.",
    version="1.0.0",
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
    return {"conditions": request.app.state.model.labels.tolist(),
            "prototypes_per_condition": MODEL_PROTOTYPES}


@app.post("/predict", response_model=Prediction)
def predict(payload: PredictionInput, request: Request):
    ranked = request.app.state.model.rank([payload.symptoms])[0]
    return Prediction(predictions=[Condition(condition=label, cosine_similarity=score)
                                   for label, score in ranked[:payload.top_k]])
