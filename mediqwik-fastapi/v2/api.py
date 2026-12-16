from typing import Annotated

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .medicine import MedicationContext


router = APIRouter(prefix="/v2", tags=["v2 API"])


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


def assess_payload(payload: V2AssessmentInput, request: Request, *, patient_cases=False, classifier=None):
    state = request.app.state
    symptoms = state.encoder.embed([payload.symptoms])
    urgency, score = state.urgency.rank(symptoms[0])[0]
    if classifier is not None:
        decision, diseases = classifier.assess(payload.symptoms)
    elif patient_cases:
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
        'disease_search_scope': ('research_differential_prototypes' if classifier is not None else
                                 'research_patient_cases' if patient_cases else
                                 'general_and_rare_phenotypes' if payload.include_rare_phenotypes else 'general'),
        'disease_match_message': None if diseases else 'No specific disease identified from the reported symptoms.',
        'disease_decision': decision,
        'emergency_alert': alert,
        'disease_interpretation': (
            'Ranked symptom references. The ranking measures textual relevance. '
            'Onset, duration, severity and relevant exposures can help distinguish similar presentations.'
        ),
        'disease_score_type': ('max_prototype_cosine' if classifier is not None else
                               'reciprocal_rank_fusion' if patient_cases else 'cross_encoder_relevance_logit'),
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
