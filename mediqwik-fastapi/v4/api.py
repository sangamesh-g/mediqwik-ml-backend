from fastapi import APIRouter, Request

from v2.api import assess_payload
from v3.api import V3AssessmentInput, attach_references


router = APIRouter(prefix="/v4", tags=["v4 experimental MPMLCC"])


@router.get("/health")
def health(request: Request):
    model = request.app.state.mpmlcc
    return {"status": "ok", "labels": len(model.labels), "prototypes": len(model.centers)}


@router.post("/predict")
@router.post("/assess")
def assess(payload: V3AssessmentInput, request: Request):
    """Return independently thresholded differential candidates for research use."""
    state = request.app.state
    result = assess_payload(payload, request, classifier=state.mpmlcc)
    result['disease_interpretation'] = (
        'Experimental differential candidates. Each score is the maximum cosine similarity '
        'to a condition prototype. Scores are neither probabilities nor confirmed diagnoses.'
    )
    return attach_references(payload, result, state)
