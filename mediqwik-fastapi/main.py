
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html
from fastapi.openapi.utils import get_openapi
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from disease_search import DiseaseSearch
from legacy_api import load_legacy_state, router as legacy_router
from medicine import MedicationContext, MedicineAssessment
from model import ResearchClassifier, SentenceEncoder
from symptom_labels import SymptomLabelDirectory
from patient_case_search import PatientCaseSearch


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.symptom_labels = SymptomLabelDirectory()
    app.state.encoder = SentenceEncoder()
    app.state.legacy = load_legacy_state(app.state.encoder)
    app.state.urgency = ResearchClassifier('urgency_v2')
    app.state.disease = DiseaseSearch()
    try:
        app.state.medicines = MedicineAssessment(app.state.disease)
        app.state.patient_cases = PatientCaseSearch(app.state.disease)
        yield
    finally:
        app.state.disease.client.close()


app = FastAPI(
    title="Mediqwik Symptom Ranking",
    description="BioMedBERT disease reference search with Qdrant and OTC label lookup. "
                "Disease relevance and experimental urgency scores have different meanings.",
    version="2.2.0",
    lifespan=lifespan,
)


router = APIRouter(prefix="/v2", tags=["v2 API"])
v3_router = APIRouter(prefix="/v3", tags=["v3 research API"])


class V2AssessmentInput(BaseModel):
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


class V3AssessmentInput(V2AssessmentInput):
    include_rare_phenotypes: Literal[False] = False


@v3_router.get("/health")
def v3_health(request: Request):
    return {"status": "ok", "patient_case_labels": len(request.app.state.patient_cases.labels)}


@v3_router.post("/predict")
@v3_router.post("/assess")
def v3_assess(payload: V3AssessmentInput, request: Request):
    """Experimental assessment using train-only patient-case retrieval."""
    return assess_payload(payload, request, patient_cases=True)


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(app.docs_url)


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/predict")
@router.post("/assess")
def assess(payload: V2AssessmentInput, request: Request):
    """Assess the reported symptoms and return condition candidates when supported.

    An empty disease_matches list includes a user-facing disease_match_message.
    """
    return assess_payload(payload, request)


def assess_payload(payload: V2AssessmentInput, request: Request, *, patient_cases=False):
    state = request.app.state
    symptoms = state.encoder.embed([payload.symptoms])
    urgency, score = state.urgency.rank(symptoms[0])[0]
    if patient_cases:
        decision, diseases = state.patient_cases.assess(payload.symptoms)
    else:
        decision, diseases = state.disease.assess(payload.symptoms, payload.include_rare_phenotypes)
    severity, alert = resolve_severity(urgency, score, decision)
    urgent = severity['predicted_urgency'] in ('Urgent', 'Emergency')
    if urgent and decision['status'] in ('insufficient_specificity', 'possible_everyday_response'):
        decision = {
            'status': 'needs_urgent_review',
            'message': 'The urgency model flagged this report for prompt review. No condition candidate was returned.',
        }
    medicine_result = state.medicines.assess(
        payload.symptoms, payload.medication_context, payload.medical_history, payload.medicine_limit, urgent,
    )

    return {
        'confidence_type': 'temperature_scaled_research_dataset_score',
        **medicine_result,
        'disease_match_status': 'retrieved_candidates' if diseases else decision['status'],
        'disease_search_scope': ('research_patient_cases' if patient_cases else
                                 'general_and_rare_phenotypes' if payload.include_rare_phenotypes else 'general'),
        'disease_match_message': None if diseases else 'No specific disease identified from the reported symptoms.',
        'disease_decision': decision,
        'emergency_alert': alert,
        'disease_interpretation': (
            'Ranked symptom references. The ranking measures textual relevance. '
            'Onset, duration, severity and relevant exposures can help distinguish similar presentations.'
        ),
        'disease_score_type': 'reciprocal_rank_fusion' if patient_cases else 'cross_encoder_relevance_logit',
        'disease_matches': diseases,
        'reported_symptoms': payload.symptoms,
        'severity_warning': severity,
    }


def resolve_severity(urgency, score, decision):
    if decision['status'] == 'escalate_review' or urgency == 'Emergency':
        alert = 'The assessment flagged a possible emergency. Seek emergency medical help now.'
        return {'predicted_urgency': 'Emergency', 'confidence': score if urgency == 'Emergency' else None,
                'warning': alert}, alert
    if urgency == 'Urgent':
        return {'predicted_urgency': urgency, 'confidence': score,
                'warning': 'The assessment flagged this report for urgent medical review.'}, None
    if urgency == 'Insufficient context' or decision['status'] in ('insufficient_specificity', 'possible_everyday_response'):
        return {'predicted_urgency': 'Insufficient context', 'confidence': None,
                'warning': 'Describe onset, duration, intensity and other symptoms.'}, None
    return {'predicted_urgency': urgency, 'confidence': score,
            'warning': 'Research estimate from synthetic triage examples. Individual urgency requires clinical assessment.'}, None



@router.post("/medicine-lookup")
def medicine_lookup(payload: V2AssessmentInput, request: Request):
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


app.include_router(legacy_router)
app.include_router(router)
app.include_router(v3_router)


@app.get("/v2/openapi.json", include_in_schema=False)
def v2_openapi():
    return get_openapi(title=f"{app.title} v2", version=app.version,
                       description=app.description, routes=router.routes)


@app.get("/v2/docs", include_in_schema=False)
def v2_docs(request: Request):
    root = request.scope.get("root_path", "").rstrip("/")
    return get_swagger_ui_html(openapi_url=f"{root}/v2/openapi.json",
                               title=f"{app.title} v2 - Swagger UI",
                               oauth2_redirect_url=f"{root}/v2/docs/oauth2-redirect")


@app.get("/v2/docs/oauth2-redirect", include_in_schema=False)
def v2_docs_oauth2_redirect():
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/v2/redoc", include_in_schema=False)
def v2_redoc(request: Request):
    root = request.scope.get("root_path", "").rstrip("/")
    return get_redoc_html(openapi_url=f"{root}/v2/openapi.json", title=f"{app.title} v2 - ReDoc")
