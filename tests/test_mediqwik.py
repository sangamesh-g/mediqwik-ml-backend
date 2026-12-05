import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import create_app
from mediqwik.algorithm import MultiPrototypeMultiLabelCosineClassifier as Classifier
from mediqwik.datasets import medicine_labels, split_records
from mediqwik.safety import MedicationSafety, label_findings
from mediqwik.schemas import Patient
from mediqwik.service import PredictionService


class FixtureEncoder:
    identity = {"name": "test-fixture", "dimension": 3}

    def encode(self, texts):
        vectors = {"cough": [1, 0, 0], "fever": [1, 0, 0], "cough, fever": [1, 0, 0],
                   "headache": [0, 1, 0], "unfamiliar": [0, 0, 1]}
        return np.array([vectors.get(text.casefold(), [0, 0, 1]) for text in texts])


@pytest.fixture
def classifier():
    matrix = np.repeat(np.eye(3), 4, axis=0)
    labels = ["condition a"] * 4 + ["condition b"] * 4 + [set()] * 4
    clf = Classifier().fit(matrix, labels, [{"source": "synthetic software fixture"}] * len(labels))
    clf.fit_thresholds(list(matrix[:, None, :]), [{row} if isinstance(row, str) else row for row in labels])
    clf.metadata = {"task": "disease", "mode": "combined", "model_version": "test",
                    "encoder": FixtureEncoder.identity}
    return clf


@pytest.fixture
def client(classifier):
    with TestClient(create_app(PredictionService({"disease": classifier}, FixtureEncoder()))) as http:
        yield http


def test_artifact_roundtrip_and_independent_labels(classifier, tmp_path):
    save_path = tmp_path / "disease.npz"
    classifier.save(save_path)
    loaded = Classifier.load(save_path)
    assert loaded.get_supported_classes() == ["condition a", "condition b"]
    assert len(loaded.predict(np.eye(3)[:2])) == 2
    assert loaded.predict(np.eye(3)[2:]) == []
    assert len(loaded.predict_top_k(np.eye(3), 1)) == 1
    with pytest.raises(ValueError, match="dimension"):
        loaded.score([[1, 0]])


def test_multiple_spherical_prototypes_and_ties():
    x = np.repeat([[1, 0], [0, 1]], 7, axis=0)
    model = Classifier(max_prototypes=3).fit(x, ["a"] * len(x))
    assert model.prototypes.shape == (2, 2)
    np.testing.assert_allclose(np.linalg.norm(model.prototypes, axis=1), [1, 1])
    assert model.get_matched_prototypes([[0, 1]])[0]["similarity_score"] == pytest.approx(1)
    assert model.predict([[0, 1]]) == []


@pytest.mark.parametrize(("text", "name", "assertion", "time", "who"), [
    ("My head is hurting", "headache", "present", "current", "patient"),
    ("My nose keeps dripping", "runny nose", "present", "current", "patient"),
    ("I feel like throwing up", "nausea", "present", "current", "patient"),
    ("I have a headaache", "headache", "uncertain", "current", "patient"),
    ("I do not have chest pain", "chest pain", "negated", "current", "patient"),
    ("I had chest pain last year", "chest pain", "present", "historical", "patient"),
    ("My father has chest pain", "chest pain", "present", "current", "family"),
])
def test_context(client, text, name, assertion, time, who):
    result = client.post("/extract/symptoms", json={"symptom_text": text}).json()
    row = next(row for row in result["symptoms"] if row["name"] == name)
    assert (row["assertion"], row["temporality"], row["experiencer"]) == (assertion, time, who)


@pytest.mark.parametrize("text", ["I cannot breathe", "Runny nose. Today I developed sudden severe chest pain.",
                                  "I feel chest pain and shortness of breath.",
                                  "Very mild cough. " * 400 + "I am struggling to breathe and have chest pain."])
def test_emergency_bypasses_models_and_medicine(client, text):
    result = client.post("/predict", json={"symptom_text": text, "proposed_medications": ["naproxen"]}).json()
    assert set(result) == {"message"}
    assert "emergency" in result["message"].lower()



@pytest.mark.parametrize("text", ["I do not have chest pain or difficulty breathing.",
                                  "My father has chest pain and difficulty breathing.",
                                  "I had chest pain and difficulty breathing last year."])
def test_context_does_not_turn_negative_history_into_emergency(client, text):
    result = client.post("/assess/severity", json={"symptom_text": text}).json()
    assert result["level"] != "emergency"


def test_single_group_separate_groups_and_unknown(client):
    def predictions(text):
        return client.post("/predict/diseases", json={"symptom_text": text}).json()

    assert len(predictions("cough")["diseases"]) == 1
    assert len(predictions("cough, fever")["diseases"]) == 1
    assert len(predictions("cough. headache")["diseases"]) == 2
    assert predictions("unfamiliar")["diseases"] == []
    assert predictions("") == {"diseases": []}


def test_overlap_differential_and_chronic_context():
    vectors = [[1, 0, 0], [0, 0, 1]]
    model = Classifier().fit(vectors, [{"alternative a", "alternative b"}, {"other"}])
    model.thresholds = {"alternative a": .9, "alternative b": .9}
    model.metadata = {"mode": "combined", "model_version": "test"}
    result = PredictionService({"disease": model}, FixtureEncoder()).predict(Patient(
        symptom_text="cough", existing_conditions=["Type 2 Diabetes"]), "disease")
    assert [item.name for item in result.diseases] == ["alternative a", "alternative b"]



def test_conflict_validation_and_body_limit(client):
    result = client.post("/predict", json={"symptom_text": "I do not have cough",
                                           "symptoms": [{"name": "cough"}]}).json()
    assert "conflicting" in result["message"]
    invalid = client.post("/predict", json={"age": -1, "symptom_text": "private text", "progression": "typo"})
    assert invalid.status_code == 422 and "private text" not in invalid.text
    assert client.post("/predict", content=b"x" * 150000).status_code == 413
    assert len(client.get("/openapi.json").json()["paths"]) == 11
    assert client.get("/docs").status_code == 200


def test_structured_timeline_conflict(client):
    result = client.post("/extract/symptoms", json={
        "symptom_text": "I have severe cough for three days.",
        "symptoms": [{"name": "cough", "duration_days": 10, "severity": 1}],
    }).json()
    assert result["symptoms"][0]["duration_days"] == 3
    assert len(result["conflicts"]) == 2


def test_opt_in_post_quota(monkeypatch):
    monkeypatch.setenv("MEDIQWIK_REQUESTS_PER_SECOND", ".01")
    with TestClient(create_app(PredictionService(catalog={}))) as http:
        assert http.post("/extract/symptoms", json={}).status_code == 200
        assert http.post("/extract/symptoms", json={}).status_code == 429
        assert http.get("/health").status_code == 200


def test_interaction_duplicate_and_unknown(client):
    body = dict(current_medications=["warfarin"], proposed_medications=["ibuprofen", "unmapped medicine"])
    result = client.post("/check/interactions", json=body).json()
    assert any(row["finding"] == "interaction_detected" for row in result["medication_alerts"])
    assert any(row["finding"] == "insufficient_information" for row in result["medication_alerts"])



def test_allergy_and_combination():
    catalog = medicine_labels()
    combo = next(item for item in catalog.values() if "acetaminophen" in item["ingredients"]
                 and len(item["ingredients"]) > 1)
    safety = MedicationSafety(catalog)
    _, rejected, interactions = safety.screen(Patient(allergies=["paracetamol"]), [combo])
    assert rejected[0]["status"] == "contraindicated_based_on_reported_allergy"
    assert not interactions
    _, rejected, interactions = safety.screen(Patient(current_medications=["acetaminophen"]), [combo])
    assert rejected
    assert any(i["status"] == "duplicate_active_ingredient" for i in interactions)


def test_label_pregnancy_renal_hepatic():
    catalog = medicine_labels()
    item = catalog["002052df-83ac-4efd-926c-b60a8f64cec4"]
    blockers, review = label_findings(Patient(pregnant=True, kidney_condition=True, liver_condition=True,
                                            perioperative_heart_surgery=True), item)
    assert blockers
    assert any("pregnancy" in item for item in review)
    assert any("kidney" in item for item in review)
    assert any("liver" in item for item in review)


def test_insufficient_medicine_evidence_abstains(client):
    result = client.post("/predict/medicines", json={"symptom_text": "unfamiliar"}).json()
    assert result["medicines_for_professional_review"] == []
    assert "closest_symptom_match" not in result


def test_split_disjointness_and_conflicting_records():
    records = [dict(text=f"distinct code {token}", label="a", source="fixture", group="")
               for token in ("red", "green", "orange", "yellow", "black", "white", "brown")]
    records.extend([dict(records[0]), dict(records[1], label="b")])
    train, valid, test, conflicts = split_records(records)
    assert conflicts == 1
    split_text = [set(row["text"] for row in split) for split in (train, valid, test)]
    assert sum(map(len, split_text)) == len(set.union(*split_text))
    assert all("distinct code green" not in split for split in split_text)


def test_json_contains_no_probability(client):
    result = client.post("/predict", json={"symptom_text": "cough"}).json()
    assert "probability" not in json.dumps(result)

def test_mixed_input_never_returns_follow_up_questions(client):
    payload = {
        "symptom_text": "Patient is experiencing a mild sore throat, runny nose, sneezing, occasional cough, and mild headache.",
        "symptoms": [
            {"name": name, "severity": severity, "duration_days": days, "onset": onset}
            for name, severity, days, onset in [
                ("sore throat", 4, 3, "gradual"), ("runny nose", 3, 3, "gradual"),
                ("sneezing", 3, 2, "sudden"), ("cough", 4, 2, "gradual"),
                ("mild headache", 3, 2, "gradual"),
            ]
        ],
        "severity": 4, "duration_days": 3, "progression": "stable", "top_k": 5,
    }
    result = client.post("/predict", json=payload)
    result.raise_for_status()
    assert "follow_up_questions" not in result.json(), result.json()
    payload["symptoms"].pop()
    assert "follow_up_questions" not in client.post("/predict", json=payload).json()
