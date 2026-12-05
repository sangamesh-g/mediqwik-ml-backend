"""Inference orchestration with independent emergency and product checks."""

import os
from pathlib import Path

from .algorithm import MultiPrototypeMultiLabelCosineClassifier
from .context import evidence_views, extract
from .datasets import ROOT, disease_name, medicine_labels
from .encoder import DEFAULT_MODEL, SentenceEncoder
from .safety import MedicationSafety, assess_urgency
from .schemas import Extraction, PatientResult


def medication_alerts(review, rejected, interactions):
    alerts = []
    for row in interactions:
        alerts.append({"products": row["products"], "finding": row["status"],
                       "ingredients": row["ingredients"]})
    for row in [*rejected, *review]:
        alerts.append({"medicine": row["medicine"], "finding": row["status"],
                       "reasons": row["reasons"]})
    return alerts


class PredictionService:
    def __init__(self, models=None, encoder=None, catalog=None):
        self.models = models or {}
        self.encoder = encoder
        self.catalog = medicine_labels() if catalog is None else catalog
        self.safety = MedicationSafety(self.catalog)

    @classmethod
    def load(cls):
        root = Path(os.getenv("MEDIQWIK_MODEL_DIR", ROOT / "models"))
        files = {"disease": os.getenv("MEDIQWIK_DISEASE_ARTIFACT", "disease"),
                 "medicine": "medicine"}
        files["disease_contextual"] = files["disease"] + "_contextual"
        models = {task: MultiPrototypeMultiLabelCosineClassifier.load(root / f"{name}.npz")
                  for task, name in files.items() if (root / f"{name}.npz").is_file()}
        if not models:
            return cls()
        encoder_name = os.getenv("MEDIQWIK_ENCODER", DEFAULT_MODEL)
        expected = next(iter(models.values())).metadata["encoder"]
        revision = os.getenv("MEDIQWIK_ENCODER_REVISION") or (
            expected["revision"] if expected["name"] == encoder_name else None)
        encoder = SentenceEncoder(encoder_name, revision,
                                  os.getenv("MEDIQWIK_DEVICE", "cpu"))
        for task, model in models.items():
            if model.metadata["encoder"] != encoder.identity or model.metadata["task"] != task:
                raise ValueError(f"{task} artifact does not match the configured encoder or task")
        return cls(models, encoder)

    def info(self):
        return dict(algorithm="MPML-C", score_type="cosine_similarity",
                    embedding_model=self.encoder.identity["name"] if self.encoder else None,
                    model_version="1.0.0" if self.models else None)

    def classes(self, task):
        model = self.models.get(task)
        return {"supported": model.get_supported_classes() if model else []}

    @staticmethod
    def parse(patient):
        symptoms, groups, conflicts, reported = extract(patient)
        return Extraction(extracted_symptoms=symptoms,
                          symptom_groups=groups, conflicts=conflicts, reported_context=reported)

    def _retrieve(self, task, views, top_k):
        model = self.models.get(task)
        if model is None or not views or not model.thresholds:
            return []
        encoded = self.encoder.encode([view[0] for view in views])
        return model.predict_top_k(encoded, top_k)

    def predict(self, patient, task="both"):
        parsed = self.parse(patient)
        symptoms = parsed.extracted_symptoms
        groups = parsed.symptom_groups
        reported = parsed.reported_context
        urgency = assess_urgency(patient, symptoms)
        if urgency.level == "emergency":
            return PatientResult(message=urgency.reason)
        diseases = []
        medicines = []
        alerts = []
        if not parsed.conflicts and task in {"both", "disease"}:
            model = self.models.get("disease")
            route = "disease"
            group_views = evidence_views("", symptoms, groups, "groups")
            disjoint = any(set(left[1]).isdisjoint(right[1])
                           for index, left in enumerate(group_views) for right in group_views[index + 1:])
            if disjoint and "disease_contextual" in self.models:
                route = "disease_contextual"
                model = self.models[route]
            views = evidence_views(patient.symptom_text, symptoms, groups,
                                   model.metadata.get("mode", "combined") if model else "combined")
            diseases = [{"name": row["label"], "cosine_similarity": row["similarity_score"]}
                        for row in self._retrieve(route, views, patient.top_k)]
        if task in {"both", "medicine"}:
            candidates = []
            scores = {}
            if not parsed.conflicts and urgency.level != "urgent_clinical_evaluation":
                views = evidence_views(patient.symptom_text, symptoms, groups)
                views.extend((disease_name(condition), [], None)
                             for condition in patient.reviewed_disease_candidates)
                for match in self._retrieve("medicine", views, patient.top_k):
                    item = self.catalog.get(match["prototype"].get("set_id"))
                    if item is None:
                        continue
                    candidates.append(item)
                    scores[item["label"]] = match["similarity_score"]
            if candidates or patient.proposed_medications or len(patient.current_medications + reported["medications"]) > 1:
                review, rejected, pairs = self.safety.screen(patient, candidates, reported)
                alerts = medication_alerts(review, rejected, pairs)
                medicines = [{"name": item["medicine"], "cosine_similarity": scores[item["medicine"]]}
                             for item in review if item["status"] == "requires_professional_review"
                             and item["medicine"] in scores]
        message = None
        if urgency.level == "urgent_clinical_evaluation":
            message = urgency.reason
        elif parsed.conflicts:
            message = "Please clarify the conflicting symptom details."
        return PatientResult(message=message, diseases=diseases if task != "medicine" else None,
                             medicines_for_professional_review=medicines if task != "disease" else None,
                             medication_alerts=alerts or None)
