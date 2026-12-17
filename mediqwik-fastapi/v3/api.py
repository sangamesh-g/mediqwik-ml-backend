from typing import Literal

from fastapi import APIRouter, Request

from v2.api import V2AssessmentInput, assess_payload

from .symptom_relief import symptom_relief


router = APIRouter(prefix="/v3", tags=["v3 research API"])


class V3AssessmentInput(V2AssessmentInput):
    include_rare_phenotypes: Literal[False] = False


@router.get("/health")
def v3_health(request: Request):
    return {"status": "ok", "patient_case_labels": len(request.app.state.patient_cases.labels)}


@router.post("/predict")
@router.post("/assess")
def v3_assess(payload: V3AssessmentInput, request: Request):
    """Find patient-case candidates and public label references for supported symptoms."""
    assessment = assess_payload(payload, request, patient_cases=True)
    return attach_references(payload, assessment, request.app.state)


def attach_references(payload, assessment, state):
    references = symptom_relief(payload, assessment, state.symptom_labels, state.symptom_mentions)
    assessment['symptom_relief_references'] = references
    if references:
        assessment['medicine_lookup_message'] = (
            'The symptom references describe public product label uses and guidance. '
            'They do not establish personal suitability.'
        )
    return assessment
