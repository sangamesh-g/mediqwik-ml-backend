"""Research reference lookup and conservative candidate filtering."""
import sqlite3
import unicodedata
from contextlib import closing

from app.schemas import Interaction, Patient

def normalize(name):
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())

def pair_key(first, second):
    return sorted((normalize(first), normalize(second)))

def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)

def check_pair(db_path, first, second):
    left, right = pair_key(first, second)
    if left == right:
        return Interaction(status="duplicate_ingredient")
    if db_path is None:
        return Interaction(status="unknown")
    with closing(connect(db_path)) as db:
        levels = db.execute("SELECT DISTINCT severity FROM interaction WHERE a=? AND b=? ORDER BY severity",
                            (left, right)).fetchall()
    return Interaction(status="found" if levels else "unknown", severity_labels=[row[0] for row in levels])

def review_candidates(evidence_path, ddi_path, presentation, patient: Patient):
    """Offline review of independently curated records. Presentation must be supplied by a reviewer."""
    if any(value is None for value in (patient.age, patient.allergies, patient.medications, patient.history,
                                       patient.pregnancy)) or patient.pregnancy in {"yes", "unknown"}:
        return [], ["missing_or_out_of_scope_patient_context"]
    if patient.age < 18 or evidence_path is None:
        return [], ["missing_evidence_or_out_of_scope_age"]
    with closing(connect(evidence_path)) as db:
        candidates = db.execute(
            "SELECT ingredient, source, contraindication FROM candidate WHERE presentation=? "
            "AND reviewed=1 ORDER BY ingredient", (presentation,)
        ).fetchall()
    allergies = set(map(normalize, patient.allergies))
    history = set(map(normalize, patient.history))
    accepted, rejected = [], []
    # Rows represent normalized single ingredients and a reviewer-coded exclusion.
    for ingredient, source, contraindication in candidates:
        reasons = []
        if normalize(ingredient) in allergies:
            reasons.append("allergy")
        if normalize(contraindication) in history:
            reasons.append("contraindication")
        for medication in patient.medications:
            interaction = check_pair(ddi_path, ingredient, medication)
            reasons.append({"found": "interaction", "unknown": "interaction_unknown",
                            "duplicate_ingredient": "duplicate_ingredient"}[interaction.status])
        if reasons:
            rejected.append({"ingredient": ingredient, "reasons": sorted(set(reasons))})
        else:
            accepted.append({"ingredient": ingredient, "source": source})
    return accepted, rejected or ([] if accepted else ["no_reviewed_candidates"])

