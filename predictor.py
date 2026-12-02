"""Shared feature extraction and calibrated ensemble inference."""
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit, logit, softmax
from sklearn.base import BaseEstimator, TransformerMixin


class SymptomPairFeatures(TransformerMixin, BaseEstimator):
    """Add weighted co-occurrence features to sparse positive symptoms."""

    def fit(self, features, y=None):
        return self

    def transform(self, features):
        features = features.tocsr()
        bucket_count = 1024
        width = features.shape[1]
        indices = []
        offsets = [0]
        for start, stop in zip(features.indptr[:-1], features.indptr[1:]):
            active = sorted(features.indices[start:stop].tolist())
            indices.extend((left * width + right) % bucket_count
                           for i, left in enumerate(active) for right in active[i + 1:])
            offsets.append(len(indices))
        pairs = sparse.csr_matrix(
            (np.full(len(indices), .3, dtype=np.float32), indices, offsets),
            shape=(features.shape[0], bucket_count),
        )
        pairs.sum_duplicates()
        return sparse.hstack((features, pairs), format="csr")

ROOT = Path(__file__).resolve().parent
DDX = {
    "fever": "E_91", "passed out": "E_159", "fainted": "E_159",
    "palpitations": "E_155", "vomiting blood": "E_210", "black stools": "E_140",
    "diarrhea": "E_51", "fatigue": "E_89", "nausea": "E_148", "chills": "E_94",
    "shortness of breath": "E_66", "difficulty breathing": "E_66",
    "bloating": "E_30", "runny nose": "E_181", "nasal congestion": "E_181",
    "muscle aches": "E_144", "cough": "E_201", "coughing": "E_201",
    "sore throat": "E_97", "dizziness": "E_76", "dizzy": "E_76",
    "difficulty swallowing": "E_65", "double vision": "E_52",
    "coughing up blood": "E_45", "wheezing": "E_214", "loss of smell": "E_103",
    "loss of appetite": "E_32", "hoarseness": "E_212", "mouth ulcers": "E_206",
}
RFV_ALIASES = {
    "coughing": "cough", "dizzy": "dizziness", "muscle aches": "muscle pain",
    "runny nose": "nasal congestion", "difficulty breathing": "shortness of breath",
}
NEGATION = re.compile(r"\b(?:no|not|never|without|denies|denied|negative for)\b")
CLAUSE = re.compile(r"[.!?;,\n]+|\b(?:but|however|except|and now|also)\b")


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", value))


def mentions(text, vocabulary):
    """Match known phrases and suppress negated clauses."""
    found = {}
    for clause in CLAUSE.split(text.casefold()):
        clause = normalize(clause)
        for phrase in vocabulary:
            match = re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", clause)
            if match and not NEGATION.search(clause[:match.start()]):
                found[phrase] = vocabulary[phrase]
    return found


def profile(codes, age=None, sex=None):
    result = {str(code): 1.0 for code in codes}
    if age is not None:
        result["age"] = age / 100
    if sex in ("male", "female"):
        result[sex] = 1.0
    return result


def model_probabilities(model, x):
    probabilities = model.predict_proba(x)
    if isinstance(probabilities, list):
        return np.column_stack([label[:, 1] for label in probabilities])
    return probabilities


def probability(bundle, features):
    x = bundle["encoder"].transform([features])
    raw = sum(weight * model_probabilities(model, x)
              for weight, model in zip(bundle["weights"], bundle["models"]))
    logits = logit(np.clip(raw, 1e-6, 1 - 1e-6))
    if bundle["task"] == "medicine":
        return expit(logits * bundle["calibration"][:, 0] + bundle["calibration"][:, 1])[0]
    return softmax(np.log(np.clip(raw, 1e-9, 1)) / bundle["calibration"], axis=1)[0]


def ranked(bundle, features, top_k, label):
    scores = probability(bundle, features)
    indices = np.argsort(-scores, kind="stable")[:top_k]
    return [{label: str(bundle["labels"][idx]), "confidence": round(float(scores[idx]), 6),
             "rank": rank} for rank, idx in enumerate(indices, 1)]


def load_models():
    return {name: joblib.load(ROOT / "models" / f"{name}.joblib")
            for name in ("disease", "medicine")}

