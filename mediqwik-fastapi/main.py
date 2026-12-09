
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from disease_search import DiseaseSearch
from medicine import MedicationContext, MedicineAssessment
from model import ResearchClassifier, SentenceEncoder
from symptom_labels import SymptomLabelDirectory


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.symptom_labels = SymptomLabelDirectory()
    app.state.encoder = SentenceEncoder()
    app.state.urgency = ResearchClassifier('urgency')
    app.state.disease = DiseaseSearch()
    try:
        app.state.medicines = MedicineAssessment(app.state.disease)
        yield
    finally:
        app.state.disease.client.close()


app = FastAPI(
    title="Mediqwik Symptom Ranking",
    description="BioMedBERT disease reference search with Qdrant and OTC label lookup. "
                "Disease relevance and experimental urgency scores have different meanings.",
    version="2.0.0",
    docs_url="/v2/docs",
    redoc_url="/v2/redoc",
    openapi_url="/v2/openapi.json",
    swagger_ui_oauth2_redirect_url="/v2/docs/oauth2-redirect",
    lifespan=lifespan,
)


router = APIRouter(prefix="/v2")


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
    medication_context: MedicationContext | None = None
    medicine_limit: int | None = Field(default=None, ge=1, le=100)


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(app.docs_url)


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/predict")
@router.post("/assess")
def assess(payload: AssessmentInput, request: Request):
    """Assess the reported symptoms and return condition candidates when supported.

    An empty disease_matches list includes a user-facing disease_match_message.
    """
    state = request.app.state
    symptoms = state.encoder.embed([payload.symptoms])
    urgency, score = state.urgency.rank(symptoms[0])[0]
    decision, diseases = state.disease.assess(payload.symptoms, payload.include_rare_phenotypes)
    insufficient_context = decision['status'] in ('insufficient_specificity', 'possible_everyday_response')
    urgent = urgency in ('Urgent', 'Emergency') or decision['status'] == 'escalate_review'
    medicine_result = state.medicines.assess(
        payload.symptoms, payload.medication_context, payload.medical_history, payload.medicine_limit, urgent,
    )

    return {
        'confidence_type': 'temperature_scaled_research_dataset_score',
        **medicine_result,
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
        'severity_warning': {
            'predicted_urgency': 'Insufficient context' if insufficient_context else urgency,
            'confidence': None if insufficient_context else score,
            'warning': ('Describe onset, duration, intensity and other symptoms. If symptoms are severe or rapidly worsening, seek urgent medical help.' if insufficient_context else
                        'Seek urgent medical assessment. OTC references do not treat an emergency.' if urgency in ('Emergency', 'Urgent') else
                        'Research estimate from synthetic triage examples. Individual urgency requires clinical assessment.'),
        },
    }


@router.post("/medicine-lookup")
def medicine_lookup(payload: AssessmentInput, request: Request):
    """Run the same necessity and safety checks without disease retrieval."""
    state = request.app.state
    vector = state.encoder.embed([payload.symptoms])[0]
    urgency = state.urgency.rank(vector)[0][0]
    disease_vector = state.disease.encoder.embed([payload.symptoms])[0]
    emergency = state.disease.decision.classify(disease_vector)['status'] == 'escalate_review'
    return state.medicines.assess(
        payload.symptoms, payload.medication_context, payload.medical_history, payload.medicine_limit,
        emergency or urgency in ('Urgent', 'Emergency'),
    )



@router.get("/conditions")
def disease_labels(request: Request, include_rare_phenotypes: bool = False):
    search = request.app.state.disease
    return {'conditions': search.labels if include_rare_phenotypes else search.general_labels}


@router.get("/medicine-labels")
def medicine_labels(
    request: Request,
    symptom: Annotated[
        list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]],
        Query(min_length=1, max_length=10, description="Repeat symptom for each short lookup term."),
    ],
):
    """Find public product label references for explicitly selected symptoms."""
    return request.app.state.symptom_labels.lookup(symptom)


app.include_router(router)
