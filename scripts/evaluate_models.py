"""Evaluate the already selected artifact against the recorded split and API gate."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.resources import load_resources
from scripts.train_models import SOURCE

def main():
    result = Path("results")
    experiment = json.loads((result / "text_experiment.json").read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != experiment["dataset_sha256"]:
        raise ValueError("Dataset does not match the recorded split")
    model_path = load_resources()["model"]
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != experiment["model_sha256"]:
        raise ValueError("Model does not match the recorded evaluation")
    model = joblib.load(model_path)
    frame = pd.read_csv(SOURCE)
    report = {}
    from app.ranking import ranking_order
    for name in ("validation", "test"):
        part = frame.iloc[experiment[name]]
        scores = model.predict_proba(part.text)
        orders = [ranking_order(row) for row in scores]
        accepted = np.array([order is not None for order in orders])
        matches = model.classes_[scores.argmax(axis=1)] == part.label.to_numpy()
        report[name] = {"cases": len(part), "accepted": int(accepted.sum()), "coverage": float(accepted.mean()),
                        "selective_accuracy": float(matches[accepted].mean()) if accepted.any() else None,
                        "reject_count": int((~accepted).sum())}
    (result / "abstention.json").write_text(json.dumps(report, indent=2))
    print(report)

if __name__ == "__main__":
    main()

