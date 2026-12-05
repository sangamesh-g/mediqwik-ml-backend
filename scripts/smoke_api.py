"""Exercise the trained application and record exact synthetic API examples."""

import json
from statistics import median
from time import perf_counter

import numpy as np
import psutil
from fastapi.testclient import TestClient

from main import app
from mediqwik.datasets import ROOT


CASES = {
    "disease_example": ("/predict/diseases", {
        "symptom_text": "My arms and legs have red, itchy, dry scaly patches.",
    }),
    "multiple_symptom_patterns": ("/predict", {
        "symptom_text": "I have a runny nose, sneezing and a sore throat for three days. "
                        "I have also been feeling extremely thirsty and urinating frequently for the last month.",
    }),
    "emergency": ("/predict", {
        "symptom_text": "I have a sore throat. Today I developed sudden severe chest pain and difficulty breathing.",
        "proposed_medications": ["naproxen"],
    }),
    "negated_emergency_signals": ("/assess/severity", {
        "symptom_text": "I do not have chest pain or difficulty breathing.",
    }),
    "interactions": ("/check/interactions", {
        "current_medications": ["warfarin"],
        "proposed_medications": ["ibuprofen", "unknown product"],
    }),
    "medication_abstention": ("/predict/medicines", {"symptom_text": "headache"}),
}


def main():
    examples = {}
    process = psutil.Process()
    starting_rss = process.memory_info().rss
    with TestClient(app) as client:
        loaded_rss = process.memory_info().rss
        health = client.get("/health").json()
        assert health["models"]["disease"] == "ready", health
        assert health["models"]["medicine"] in {"ready", "uncalibrated"}, health
        assert client.get("/classes/diseases").json()["supported"]
        assert client.get("/docs").status_code == 200
        for name, (path, request) in CASES.items():
            timings = []
            for _ in range(3):
                start = perf_counter()
                response = client.post(path, json=request)
                timings.append((perf_counter() - start) * 1000)
            response.raise_for_status()
            examples[name] = dict(endpoint=path, request=request, response=response.json(),
                                  warm_http_ms_median=round(median(timings), 2))
        emergency = examples["emergency"]["response"]
        assert emergency["status"] == "emergency_referral" and not emergency["medicine_predictions"]
        assert not emergency["follow_up_questions"]
        assert examples["negated_emergency_signals"]["response"]["level"] != "emergency"
        assert any(row["status"] == "interaction_detected"
                   for row in examples["interactions"]["response"]["drug_interactions"])
        assert examples["disease_example"]["response"]["disease_predictions"]
        if health["models"]["medicine"] == "uncalibrated":
            assert not examples["medication_abstention"]["response"]["medicine_predictions"]
        encoder = app.state.service.encoder
        prefix = " check-in" * 450
        encoded = encoder.encode([prefix + " mild itching", prefix + " chest pain"])
        assert encoded.shape == (2, encoder.identity["dimension"])
        np.testing.assert_allclose(np.linalg.norm(encoded, axis=1), [1, 1], atol=1e-5)
        assert not np.allclose(encoded[0], encoded[1])
        after_examples_rss = process.memory_info().rss
    output = ROOT / "reports/api_examples.json"
    output.write_text(json.dumps(dict(health=health, synthetic_cases=examples,
                                      runtime_rss_bytes=dict(before_startup=starting_rss,
                                                             models_loaded=loaded_rss,
                                                             after_examples=after_examples_rss),
                                      long_text_tail_changes_embedding=True), indent=2), encoding="utf8")
    print(f"{len(examples)} end-to-end cases verified. Examples saved to {output}.")


if __name__ == "__main__":
    main()
