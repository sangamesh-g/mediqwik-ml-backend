"""Run with uvicorn main:app."""

import json
import os
from contextlib import asynccontextmanager
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from mediqwik.datasets import ROOT
from mediqwik.safety import assess_urgency
from mediqwik.schemas import Extraction, InteractionAssessment, Patient, Prediction, Urgency
from mediqwik.service import PredictionService


class RequestLimits:
    def __init__(self, app, limit, requests_per_second):
        self.app, self.limit = app, limit
        self.rate = requests_per_second
        self.capacity = max(1, self.rate)
        self.tokens = self.capacity
        self.updated = monotonic()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        if self.rate > 0:
            now = monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens < 1:
                return await JSONResponse({"detail": "Request rate limit exceeded"}, 429,
                                          headers={"Retry-After": "1"})(scope, receive, send)
            self.tokens -= 1
        chunks, size = [], 0
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            size += len(chunk)
            if size > self.limit:
                return await JSONResponse({"detail": "Request body too large"}, 413)(scope, receive, send)
            chunks.append(chunk)
            if not event.get("more_body"):
                break
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {"type": "http.request", "body": b"".join(chunks)}
            return await receive()

        return await self.app(scope, replay, send)


def create_app(service=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = service if service is not None else PredictionService.load()
        yield

    app = FastAPI(title="MediQwik", version="1.0.0", lifespan=lifespan,
                  description="Research-only semantic decision support. Scores are cosine similarities.")
    app.add_middleware(RequestLimits, limit=int(os.getenv("MEDIQWIK_MAX_BODY", "131072")),
                       requests_per_second=float(os.getenv("MEDIQWIK_REQUESTS_PER_SECOND", "0")))
    origins = [origin.strip() for origin in os.getenv("MEDIQWIK_CORS", "").split(",") if origin.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": row["loc"], "type": row["type"]} for row in exc.errors()]})

    @app.post("/predict", response_model=Prediction)
    def predict(patient: Patient, request: Request):
        return request.app.state.service.predict(patient)

    @app.post("/predict/diseases", response_model=Prediction)
    def diseases(patient: Patient, request: Request):
        return request.app.state.service.predict(patient, "disease")

    @app.post("/predict/medicines", response_model=Prediction)
    def medicines(patient: Patient, request: Request):
        return request.app.state.service.predict(patient, "medicine")

    @app.post("/extract/symptoms", response_model=Extraction)
    def extract(patient: Patient, request: Request):
        return request.app.state.service.parse(patient)

    @app.post("/assess/severity", response_model=Urgency)
    def severity(patient: Patient, request: Request):
        parsed = request.app.state.service.parse(patient)
        return assess_urgency(patient, parsed.extracted_symptoms)

    @app.post("/check/interactions", response_model=InteractionAssessment)
    def interactions(patient: Patient, request: Request):
        service = request.app.state.service
        parsed = service.parse(patient)
        urgency = assess_urgency(patient, parsed.extracted_symptoms)
        emergency = urgency.level == "emergency"
        review, rejected, entries = service.safety.screen(patient, reported=parsed.reported_context,
                                                          emergency=emergency)
        return dict(status="blocked_by_emergency_assessment" if emergency else
                    "findings_detected" if entries or rejected else "interaction_coverage_unknown",
                    drug_interactions=entries, medicines_for_review=review, rejected_medicines=rejected,
                    severity=urgency)

    @app.get("/classes/diseases")
    def disease_classes(request: Request):
        return request.app.state.service.classes("disease")

    @app.get("/classes/medicines")
    def medicine_classes(request: Request):
        return request.app.state.service.classes("medicine")

    @app.get("/models/info")
    def model_info(request: Request):
        return request.app.state.service.info()

    @app.get("/datasets/info")
    def dataset_info():
        path = ROOT / "reports/dataset_registry.json"
        return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {"datasets": []}

    @app.get("/health")
    def health(request: Request):
        service = request.app.state.service
        return {"status": "ok", "models": {key: ("ready" if service.models[key].thresholds else "uncalibrated")
                                           if key in service.models else "unavailable"
                                           for key in ("disease", "medicine")}}

    return app


app = create_app()
