"""Offline ED triage and synthetic structured-evidence experiments."""
import argparse
import ast
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.train_models import measure

def ed():
    with ZipFile("data/nhamcs_ed_2022/ed2022-stata.zip") as archive:
        with archive.open(next(name for name in archive.namelist() if name.endswith(".dta"))) as handle:
            data = pd.read_stata(handle, convert_categoricals=False)
    data.columns = data.columns.str.lower()
    numeric = ["age", "tempf", "pulse", "respr", "bpsys", "bpdias", "popct"]
    categorical = ["sex", "arrems"]
    data = data.loc[data.immedr.isin([1, 2, 3, 4, 5]), numeric + categorical + ["immedr"]].copy()
    for column in numeric + categorical:
        data[column] = data[column].where(data[column] >= 0)
    x = data.drop(columns="immedr")
    y = np.where(data.immedr <= 2, "immediate_or_emergent", "other_recorded_triage")
    tr, te = train_test_split(np.arange(len(y)), test_size=.25, random_state=42, stratify=y)
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    models = {
        "majority": DummyClassifier(),
        "balanced_logistic": LogisticRegression(class_weight="balanced", max_iter=1000),
        "balanced_forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=10, class_weight="balanced",
                                                   random_state=42, n_jobs=2),
        "balanced_extra_trees": ExtraTreesClassifier(n_estimators=150, min_samples_leaf=10, class_weight="balanced",
                                                      random_state=42, n_jobs=2),
    }
    return {"n_train": len(tr), "n_test": len(te), "features": numeric + categorical,
            "results": {name: measure_if_supported(make_pipeline(prep, model).fit(x.iloc[tr], y[tr]), x.iloc[te], y[te])
                        for name, model in models.items()}}

def measure_if_supported(model, x, y):
    if len(model.classes_) == 2:
        from sklearn.metrics import classification_report, confusion_matrix, log_loss, average_precision_score
        probabilities = model.predict_proba(x)
        prediction = model.classes_[probabilities.argmax(axis=1)]
        return {"classification": classification_report(y, prediction, output_dict=True, zero_division=0),
                "labels": model.classes_.tolist(), "confusion_matrix": confusion_matrix(y, prediction).tolist(),
                "log_loss": log_loss(y, probabilities, labels=model.classes_),
                "average_precision": average_precision_score(y == "immediate_or_emergent", probabilities[:, 0])}
    return measure(model, x, y)

def ddx_rows(path, max_rows, seed):
    columns = ["AGE", "SEX", "EVIDENCES", "PATHOLOGY"]
    samples = []
    with ZipFile(path) as archive:
        if len(archive.namelist()) != 1:
            raise ValueError("Unexpected DDX archive members")
        with archive.open(archive.namelist()[0]) as handle:
            for idx, frame in enumerate(pd.read_csv(handle, usecols=columns, chunksize=25000)):
                # Stratified upstream splits are retained. Sample uniformly from each chunk.
                frame = frame.sample(n=min(max_rows, len(frame)), random_state=seed + idx)
                samples.append(frame)
    data = pd.concat(samples, ignore_index=True).sample(n=min(sum(map(len, samples)), max_rows), random_state=seed)
    features, labels, keys = [], [], []
    for row in data.itertuples(index=False):
        evidences = sorted(set(ast.literal_eval(row.EVIDENCES)))
        features.append({"age": int(row.AGE), "sex": row.SEX, **{f"evidence:{item}": 1 for item in evidences}})
        labels.append(row.PATHOLOGY)
        keys.append((row.AGE, row.SEX, tuple(evidences)))
    return features, np.array(labels), keys

def ddx():
    paths = [Path("data/raw/ddxplus/release_train_patients.zip"),
             Path("data/ddxplus_english_v2/release_validate_patients.zip"),
             Path("data/ddxplus_english_v2/release_test_patients.zip")]
    seen = set()
    partitions = []
    for idx, (path, size) in enumerate(zip(paths, [30000, 5000, 5000])):
        x, y, keys = ddx_rows(path, size, 42 + idx)
        keep = []
        for i, key in enumerate(keys):
            if key not in seen:
                keep.append(i)
                seen.add(key)
        partitions.append(([x[i] for i in keep], y[keep]))
    train, val, test = partitions
    models = {"logistic": LogisticRegression(max_iter=500),
              "extra_trees": ExtraTreesClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=2, random_state=42)}
    fitted = {name: make_pipeline(DictVectorizer(), model).fit(*train) for name, model in models.items()}
    scores = {name: measure(model, *val) for name, model in fitted.items()}
    selected = max(scores, key=lambda name: scores[name]["classification"]["macro avg"]["f1-score"])
    return {"sizes": [len(p[1]) for p in partitions], "selected": selected, "validation": scores,
            "test": measure(fitted[selected], *test)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["ed", "ddx"])
    kind = parser.parse_args().kind
    payload = {"ed": ed, "ddx": ddx}[kind]()
    Path("results").mkdir(exist_ok=True)
    Path(f"results/structured_{kind}.json").write_text(json.dumps(payload, indent=2))
    print(kind, "evaluation saved")


