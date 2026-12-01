"""Deterministic retrospective comparison on the archived Symptom2Disease corpus."""
import hashlib
import json
import platform
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

SOURCE = Path("data/symptom2disease/Symptom2Disease.csv")

def groups_for(texts):
    tokens = [set(re.findall(r"\w+", text.casefold())) for text in texts]
    parents = list(range(len(texts)))

    def root(idx):
        while parents[idx] != idx:
            idx = parents[idx]
        return idx

    for i, left in enumerate(tokens):
        for j, right in enumerate(tokens[:i]):
            common = len(left & right)
            if common and common / (len(left) + len(right) - common) >= .75:
                parents[root(i)] = root(j)
    return [root(idx) for idx in range(len(texts))]

def candidates():
    word = lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    lr = lambda: LogisticRegression(C=5, max_iter=1000, random_state=42)
    members = {
        "nb_tfidf": make_pipeline(word(), MultinomialNB(alpha=.25)),
        "lr_word": make_pipeline(word(), lr()),
        "lr_char": make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                                  sublinear_tf=True), lr()),
        "svm_word": make_pipeline(word(), LinearSVC(random_state=42)),
    }
    # The supervised calibration folds are assigned inside the training partition.
    return members

def measure(model, x, y):
    start = time.perf_counter()
    probabilities = model.predict_proba(x)
    ms = (time.perf_counter() - start) * 1000 / len(x)
    labels = model.classes_
    prediction = labels[probabilities.argmax(axis=1)]
    maximum = probabilities.max(axis=1)
    correct = prediction == y
    ece = sum(float(mask.mean() * abs(maximum[mask].mean() - correct[mask].mean()))
              for lo in np.arange(0, 1, .1)
              if (mask := (maximum > lo) & (maximum <= lo + .1)).any())
    return {"accuracy": accuracy_score(y, prediction),
            "classification": classification_report(y, prediction, labels=labels, output_dict=True, zero_division=0),
            "top3": top_k_accuracy_score(y, probabilities, k=3, labels=labels),
            "log_loss": log_loss(y, probabilities, labels=labels), "ece_10": ece,
            "batch_ms_per_case": ms, "labels": labels.tolist(),
            "confusion_matrix": confusion_matrix(y, prediction, labels=labels).tolist()}

def main():
    frame = pd.read_csv(SOURCE)
    x, y = frame.text.to_numpy(), frame.label.to_numpy()
    groups = np.array(groups_for(x))
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(x, y, groups))
    test, val = folds[0][1], folds[1][1]
    train = np.setdiff1d(folds[0][0], val)
    assert not set(groups[train]) & set(groups[val]) and not set(groups[test]) & set(groups[val])
    assert not set(groups[train]) & set(groups[test])
    assert all(set(y[partition]) == set(y) for partition in (train, val, test))
    svc_folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(x[train], y[train], groups[train]))
    members = candidates()
    members["svm_word"] = CalibratedClassifierCV(members["svm_word"], cv=svc_folds)
    estimators = {**members, "nb_count": make_pipeline(CountVectorizer(), MultinomialNB()),
                  "uniform": VotingClassifier(list(members.items()), voting="soft"),
                  "weighted": VotingClassifier(list(members.items()), voting="soft", weights=[1, 2, 2, 1])}
    scores = {}
    for name, model in estimators.items():
        model.fit(x[train], y[train])
        scores[name] = measure(model, x[val], y[val])
    winner = max(scores, key=lambda name: (scores[name]["classification"]["macro avg"]["f1-score"],
                                            -scores[name]["log_loss"]))
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    model_path = out / "research_model.joblib"
    joblib.dump(estimators[winner], model_path, compress=3)
    model = joblib.load(model_path)
    noisy = [re.sub(r"[^\w\s]", "", text.lower()).replace("ing ", "ign ") for text in x[test]]
    result = {"dataset_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "python": platform.python_version(), "scikit_learn": sklearn.__version__,
              "n_groups": len(set(groups)), "train": train.tolist(), "validation": val.tolist(), "test": test.tolist(),
              "winner": winner, "model_size": model_path.stat().st_size,
              "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
              "parameters": {name: {key: str(value) for key, value in m.get_params().items()}
                             for name, m in estimators.items()},
              "validation_metrics": scores, "test_metrics": measure(model, x[test], y[test]),
              "noisy_test_metrics": measure(model, noisy, y[test])}
    Path("results").mkdir(exist_ok=True)
    Path("results/text_experiment.json").write_text(json.dumps(result, indent=2))
    print(winner, {k: result["test_metrics"][k] for k in ("accuracy", "top3", "log_loss", "ece_10")})

if __name__ == "__main__":
    main()

