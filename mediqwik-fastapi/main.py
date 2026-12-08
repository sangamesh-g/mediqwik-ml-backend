
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from disease_search import DiseaseSearch
from medicine import MedicineLookup
from model import ResearchClassifier, SentenceEncoder


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.encoder = SentenceEncoder()
    app.state.urgency = ResearchClassifier('urgency')
    app.state.medicines = MedicineLookup(app.state.encoder)
    app.state.disease = DiseaseSearch()
    try:
        yield
    finally:
        app.state.disease.client.close()


app = FastAPI(
    title="Mediqwik Symptom Ranking",
    description="BioMedBERT disease reference search with Qdrant and OTC label lookup. "
                "Disease relevance and experimental urgency scores have different meanings.",
    version="5.2.0",
    lifespan=lifespan,
)


class AssessmentInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    symptoms: str = Field(min_length=1, max_length=2000, examples=[
        "Burning when urinating, frequent urge and lower abdominal pressure."
    ])
    medical_history: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=10, examples=[['diabetes', 'heart disease']],
    )
    include_rare_phenotypes: bool = Field(
        default=False, description="Include HPO and Orphanet rare-condition phenotype profiles in reference search.",
    )
    medicine_limit: int | None = Field(default=None, ge=1, le=100)


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
@app.post("/assess")
def assess(payload: AssessmentInput, request: Request):
    """Assess the reported symptoms and return condition candidates when supported.

    An empty disease_matches list includes a user-facing disease_match_message.
    """
    state = request.app.state
    symptoms = state.encoder.embed([payload.symptoms])
    history = state.encoder.embed(payload.medical_history) if payload.medical_history else []
    urgency, score = state.urgency.rank(symptoms[0])[0]
    decision, diseases = state.disease.assess(payload.symptoms, payload.include_rare_phenotypes)
    insufficient_context = decision['status'] in ('insufficient_specificity', 'possible_everyday_response')
    references = state.medicines.rank(symptoms[0], history, payload.medicine_limit)

    return {
        'confidence_type': 'temperature_scaled_research_dataset_score',
        'medicine_score_type': 'uncalibrated_cosine_similarity',
        'medicine_lookup_withheld': False,
        'medicine_reference_only': True,
        'medicine_lookup_status': 'label_matches' if references else 'no_matching_otc_indication',
        'disease_match_status': 'retrieved_candidates' if diseases else decision['status'],
        'disease_search_scope': 'general_and_rare_phenotypes' if payload.include_rare_phenotypes else 'general',
        'disease_match_message': None if diseases else 'No specific disease identified from the reported symptoms.',
        'disease_decision': decision,
        'emergency_alert': decision['message'] if decision['status'] == 'escalate_review' else None,
        'disease_interpretation': (
            'Ranked symptom references. The ranking measures textual relevance. '
            'Onset, duration, severity and relevant exposures can help distinguish similar presentations.'
        ),
        'disease_score_type': 'cross_encoder_relevance_logit',
        'disease_matches': diseases,
        'reported_symptoms': payload.symptoms,
        'medicines': references,
        'severity_warning': {
            'predicted_urgency': 'Insufficient context' if insufficient_context else urgency,
            'confidence': None if insufficient_context else score,
            'warning': ('Describe onset, duration, intensity and other symptoms. If symptoms are severe or rapidly worsening, seek urgent medical help.' if insufficient_context else
                        'Seek urgent medical assessment. OTC references do not treat an emergency.' if urgency in ('Emergency', 'Urgent') else
                        'Research estimate from synthetic triage examples. Individual urgency requires clinical assessment.'),
        },
    }


@app.post("/medicine-lookup")
def medicine_lookup(payload: AssessmentInput, request: Request):
    """Search source labels independently of a patient assessment."""
    state = request.app.state
    vector = state.encoder.embed([payload.symptoms])[0]
    history = state.encoder.embed(payload.medical_history) if payload.medical_history else []
    return {
        'reference_only': True,
        'score_type': 'uncalibrated_cosine_similarity',
        'medicines': state.medicines.rank(vector, history, payload.medicine_limit),
    }


@app.get("/conditions")
def disease_labels(request: Request, include_rare_phenotypes: bool = False):
    search = request.app.state.disease
    return {'conditions': search.labels if include_rare_phenotypes else search.general_labels}
