from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html, get_swagger_ui_oauth2_redirect_html
from fastapi.openapi.utils import get_openapi
from fastapi.responses import RedirectResponse

from shared.model import ResearchClassifier, SentenceEncoder
from v1 import load_legacy_state, router as legacy_router
from v2.api import router as v2_router
from v2.disease_search import DiseaseSearch
from v2.medicine import MedicineAssessment
from v2.symptom_labels import SymptomLabelDirectory
from v3.api import router as v3_router
from v3.patient_case_search import PatientCaseSearch
from v3.symptom_mentions import SymptomMentions
from v4.api import router as v4_router
from v4.classifier import PrototypeClassifier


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
        app.state.mpmlcc = PrototypeClassifier(app.state.disease)
        app.state.symptom_mentions = SymptomMentions(app.state.disease.encoder,
                                                     app.state.symptom_labels.supported_symptoms)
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


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(app.docs_url)


app.include_router(legacy_router)
app.include_router(v2_router)
app.include_router(v3_router)
app.include_router(v4_router)


@app.get("/v2/openapi.json", include_in_schema=False)
def v2_openapi():
    return get_openapi(title=f"{app.title} v2", version=app.version,
                       description=app.description, routes=v2_router.routes)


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
