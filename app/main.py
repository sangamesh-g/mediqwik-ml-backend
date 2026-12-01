import asyncio
import hmac
import logging
import os
import warnings
from contextlib import asynccontextmanager
from uuid import UUID

import joblib
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from redis import Redis
from redis.exceptions import RedisError
from sklearn.exceptions import InconsistentVersionWarning

from app.ranking import ranking_order
from app.references import check_pair
from app.resources import load_resources
from app.schemas import Assessment, Interaction, Pair, Patient, RankedCondition
from app.triage import screen

log = logging.getLogger("mediqwik")

def startup_resources():
    resources = load_resources()
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(resources["model"])
    if len(model.classes_) < 5 or not callable(model.predict_proba):
        raise ValueError("unexpected model interface")
    return model, resources.get("ddi")

@asynccontextmanager
async def lifespan(app):
    app.state.model = None
    app.state.ddi = None
    app.state.redis = None
    if url := os.getenv("REDIS_URL"):
        app.state.redis = Redis.from_url(url, socket_timeout=.2, socket_connect_timeout=.2,
                                         retry_on_timeout=False)

    async def initialize():
        try:
            app.state.model, app.state.ddi = await asyncio.to_thread(startup_resources)
        except Exception:
            log.error("Required artifact initialization failed")

    init = asyncio.create_task(initialize())
    try:
        yield
    finally:
        await init
        if app.state.redis is not None:
            app.state.redis.close()

app = FastAPI(title="MEDIQWIK AI Research API", version="0.1.0", lifespan=lifespan)

@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={"detail": [
        {"type": error["type"], "loc": error["loc"], "msg": "Invalid field"}
        for error in exc.errors()
    ]})

research_key_header = APIKeyHeader(name="X-Research-Key", auto_error=False, scheme_name="ResearchKey")

def research_access(x_research_key: str | None = Depends(research_key_header)):
    configured = os.getenv("RESEARCH_API_KEY")
    if not configured:
        raise HTTPException(503, "Research key is not configured on the server")
    if not hmac.compare_digest((x_research_key or "").encode(), configured.encode()):
        raise HTTPException(403, "Research access required")

def limit(request):
    client = request.app.state.redis
    if client is None:
        return
    try:
        # One shared request budget, independent of patient identity or request content.
        count = client.eval("local n=redis.call('INCR',KEYS[1]); "
                            "if n==1 then redis.call('EXPIRE',KEYS[1],60) end; return n",
                            1, "mediqwik:prediction_rate")
    except RedisError:
        return
    if count > 120:
        raise HTTPException(429, "Research prediction limit reached")

@app.get("/health")
def health():
    return {"status": "alive"}

@app.get("/ready")
def ready(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "Verified model unavailable")
    return {"status": "ready", "ddi_available": request.app.state.ddi is not None}

@app.get("/api/v1/model-info")
def model_info(request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(503, "Verified model unavailable")
    members = getattr(model, "estimators", [])
    weights = getattr(model, "weights", None)
    return {"type": type(model).__name__, "labels": model.classes_.tolist(),
            "ensemble_members": [
                {"name": name, "weight": weights[index] if weights is not None else 1}
                for index, (name, estimator) in enumerate(members) if estimator != "drop"
            ],
            "score_type": "uncalibrated_research_rank", "medication_output": "disabled"}

@app.post("/api/v1/assess")
@app.post("/api/v1/predict")
def assess(patient: Patient, request: Request, x_research_key: str | None = Depends(research_key_header),
           include_research_scores: bool = False) -> Assessment:
    result = screen(patient)
    if result.routing != "undetermined":
        return result
    if os.getenv("APP_ENV", "development") != "development":
        research_access(x_research_key)
    if len(patient.symptoms.split()) < 3:
        result.reasons.append("insufficient_description")
        result.ranking_explanation = "Provide a fuller symptom description for the research model to score."
        return result
    model = request.app.state.model
    if model is None:
        result.reasons.append("model_unavailable")
        return result
    limit(request)
    probabilities = model.predict_proba([patient.symptoms])[0]
    order = ranking_order(probabilities)
    if include_research_scores:
        result.research_scores = [
            RankedCondition(label=model.classes_[i], model_score=float(probabilities[i]))
            for i in probabilities.argsort()[::-1][:patient.top_k]
        ]
    if order is None:
        result.ranking_status = "abstained"
        result.ranking_explanation = "The ensemble scores were too low or too close to support a condition ranking."
        result.reasons.append("ranking_abstention")
        return result
    result.ranking_status = "ranked"
    result.conditions = [RankedCondition(label=model.classes_[i], model_score=float(probabilities[i]))
                         for i in order[:patient.top_k]]
    result.reasons.append("experimental_closed_set_ranking")
    return result

@app.post("/api/v1/drug-interactions/check", dependencies=[Depends(research_access)])
def interaction(pair: Pair, request: Request) -> Interaction:
    return check_pair(request.app.state.ddi, pair.first, pair.second)

@app.post("/api/v1/jobs/reference-audit", status_code=202, dependencies=[Depends(research_access)])
def submit_job():
    from app.workers import reference_audit

    try:
        return {"id": reference_audit.apply_async(retry=False).id}
    except Exception:
        raise HTTPException(503, "Research queue unavailable") from None

@app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(research_access)])
def job_status(job_id: UUID):
    from app.workers import celery

    try:
        metadata = celery.backend.get_task_meta(str(job_id))
        state = metadata["status"]
        return {"state": state, "result": metadata["result"] if state == "SUCCESS" else None}
    except Exception:
        raise HTTPException(503, "Research result store unavailable") from None
