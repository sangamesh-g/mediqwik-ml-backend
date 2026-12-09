from typing import Literal

from fastapi import APIRouter, Request

from v2.api import V2AssessmentInput, assess_payload


router = APIRouter(prefix="/v3", tags=["v3 research API"])


class V3AssessmentInput(V2AssessmentInput):
    include_rare_phenotypes: Literal[False] = False


@router.get("/health")
def v3_health(request: Request):
    return {"status": "ok", "patient_case_labels": len(request.app.state.patient_cases.labels)}


@router.post("/predict")
@router.post("/assess")
def v3_assess(payload: V3AssessmentInput, request: Request):
    """Experimental assessment using train-only patient-case retrieval."""
    return assess_payload(payload, request, patient_cases=True)
