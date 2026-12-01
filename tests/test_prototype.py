import hashlib
import sqlite3
import time
from contextlib import closing

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main, resources
from app.references import check_pair, review_candidates
from app.schemas import Patient
from app.triage import screen

@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("RESEARCH_API_KEY", "test-key")
    monkeypatch.delenv("REDIS_URL", raising=False)
    with TestClient(main.app) as client:
        yield client

def test_emergency_before_model_and_redis(api, monkeypatch):
    def forbidden(*args):
        pytest.fail("Emergency route reached prediction infrastructure")
    monkeypatch.setattr(main, "limit", forbidden)
    response = api.post("/api/v1/predict", json={"symptoms": "I can’t breathe right now"})
    assert response.status_code == 200
    assert response.json()["routing"] == "emergency"
    assert response.json()["conditions"] == []
    assert response.json()["medication_output"] == "disabled"

def test_missing_and_invalid_inputs(api):
    invalid = api.post("/api/v1/assess", json={"symptoms": "private placeholder", "age": -2})
    assert invalid.status_code == 422
    assert "private placeholder" not in invalid.text
    result = api.post("/api/v1/assess", json={"symptoms": "headache"}).json()
    assert result["routing"] == "undetermined"
    assert "insufficient_description" in result["reasons"]

def test_severity_not_model_confidence():
    result = screen(Patient(symptoms="Excruciating pain for 3 hours"))
    assert result.routing == "urgent"
    assert result.context["duration_mention"] == "3 hours"

def test_access(api):
    assert api.post("/api/v1/drug-interactions/check", json={"first": "a", "second": "b"}).status_code == 403

def test_saved_model_and_redis_failure(api, monkeypatch):
    if not resources.Path("config/resources.json").exists() or not resources.Path("artifacts/research_model.joblib").exists():
        pytest.skip("Run local training to exercise the verified model")
    for _ in range(100):
        if api.get("/ready").status_code == 200:
            break
        time.sleep(.05)
    assert api.get("/health").status_code == 200
    assert api.get("/ready").status_code == 200

    class Unavailable:
        def eval(self, *args):
            raise main.RedisError("unavailable")
        def close(self):
            pass

    main.app.state.redis = Unavailable()
    result = api.post("/api/v1/assess", json={
        "symptoms": "For several weeks my skin has developed thick dry silver scales with itchy red plaques on my elbows and knees. My scalp is flaky and the patches crack and bleed."
    }).json()
    assert result["conditions"][0]["label"] == "Psoriasis"
    assert result["medication_output"] == "disabled"


@pytest.fixture
def references(tmp_path):
    ddi = tmp_path / "ddi.sqlite"
    evidence = tmp_path / "evidence.sqlite"
    with closing(sqlite3.connect(ddi)) as db, db:
        db.execute("CREATE TABLE interaction (a TEXT, b TEXT, severity TEXT)")
        db.executemany("INSERT INTO interaction VALUES (?,?,?)", [
            ("fictional a", "fictional current", "Major"), ("fictional a", "fictional current", "Minor")])
    with closing(sqlite3.connect(evidence)) as db, db:
        db.execute("CREATE TABLE candidate (presentation TEXT, ingredient TEXT, source TEXT, contraindication TEXT, reviewed INTEGER)")
        db.executemany("INSERT INTO candidate VALUES (?,?,?,?,?)", [
            ("fixture", "Fictional A", "synthetic evidence A", "fictional history", 1),
            ("fixture", "Fictional B", "synthetic evidence B", "", 1),
            ("fixture", "Fictional C", "unreviewed", "", 0)])
    return evidence, ddi

def test_research_candidates(references):
    evidence, ddi = references
    base = dict(symptoms="fictional case only", age=30, history=["Fictional History"],
                allergies=[" FICTIOnAL A "], medications=[], pregnancy="no")
    accepted, rejected = review_candidates(evidence, ddi, "fixture", Patient(**base))
    assert [candidate["ingredient"] for candidate in accepted] == ["Fictional B"]
    assert rejected[0]["reasons"] == ["allergy", "contraindication"]
    base["medications"] = ["Fictional Current"]
    accepted, rejected = review_candidates(evidence, ddi, "fixture", Patient(**base))
    assert not accepted
    assert "interaction" in rejected[0]["reasons"]
    assert "interaction_unknown" in rejected[1]["reasons"]
    base["medications"] = None
    assert review_candidates(evidence, ddi, "fixture", Patient(**base))[0] == []
    assert check_pair(ddi, "fictional current", "fictional a").severity_labels == ["Major", "Minor"]
    assert check_pair(ddi, "fictional current", "new").status == "unknown"
    assert check_pair(ddi, "fictional current", " Fictional Current ").status == "duplicate_ingredient"

def test_resource_download_and_cache(tmp_path, monkeypatch):
    body = b"fixture bytes"
    calls = []

    def fetch(*args, **kwargs):
        calls.append(args)
        response = httpx.Response(200, content=body, request=httpx.Request("GET", args[1]))
        class Context:
            def __enter__(self):
                return response
            def __exit__(self, *args):
                response.close()
        return Context()

    monkeypatch.setattr(resources.httpx, "stream", fetch)
    monkeypatch.setattr(resources.time, "sleep", lambda _: None)
    entry = {"path": "test.bin", "size": len(body), "sha256": hashlib.sha256(body).hexdigest(),
             "format": "joblib", "provider": "https", "url": "https://example.test/test",
             "allowed_hosts": ["example.test"]}
    assert resources.resolve(entry, tmp_path).read_bytes() == body
    assert resources.resolve(entry, tmp_path).read_bytes() == body
    assert len(calls) == 1
    entry["sha256"] = "0" * 64
    with pytest.raises(resources.ResourceError):
        resources.resolve(entry, tmp_path)
    assert len(calls) == 4
    assert list(tmp_path.iterdir()) == [tmp_path / "test.bin"]
    entry["path"] = "../other"
    with pytest.raises(resources.ResourceError):
        resources.resolve(entry, tmp_path)

def test_celery_task(monkeypatch):
    from app import workers
    monkeypatch.setattr(workers, "load_resources", lambda: {})
    assert workers.reference_audit.apply(throw=True).result == {"ddi_available": False}




def test_headache_reports_model_abstention_and_opt_in_scores(api):
    if not resources.Path("artifacts/research_model.joblib").exists():
        pytest.skip("Requires the local research artifact")
    for _ in range(100):
        if api.get("/ready").status_code == 200:
            break
        time.sleep(.05)
    model = api.get("/api/v1/model-info").json()
    assert [item["weight"] for item in model["ensemble_members"]] == [1, 2, 2, 1]
    payload = {"symptoms": "I have a moderate headache for 12 hours",
               "intensity": "moderate", "duration_hours": 12, "onset": "sudden"}
    normal = api.post("/api/v1/assess", json=payload).json()
    assert normal["ranking_status"] == "abstained"
    assert normal["conditions"] == []
    assert normal["research_scores"] is None
    scores = api.post("/api/v1/assess?include_research_scores=true", json=payload).json()
    assert scores["ranking_status"] == "abstained"
    assert scores["conditions"] == []
    assert len(scores["research_scores"]) == 3
    urgent = api.post("/api/v1/assess?include_research_scores=true",
                      json={**payload, "intensity": "severe"}).json()
    assert urgent["routing"] == "emergency"
    assert urgent["reasons"] == ["sudden_severe_headache"]
    assert urgent["ranking_status"] == "not_run"
    assert urgent["research_scores"] is None

def test_research_key_configuration_and_swagger(api, monkeypatch):
    pair = {"first": "Fictional A", "second": "Fictional B"}
    path = "/api/v1/drug-interactions/check"
    assert api.post(path, json=pair, headers={"X-Research-Key": "wrong"}).status_code == 403
    assert api.post(path, json=pair, headers={"X-Research-Key": "test-key"}).status_code == 200
    assert api.get("/openapi.json").json()["components"]["securitySchemes"]["ResearchKey"]["name"] == "X-Research-Key"
    monkeypatch.delenv("RESEARCH_API_KEY")
    assert api.post(path, json=pair).status_code == 503
