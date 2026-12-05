"""Inference orchestration with independent emergency and product checks."""

import os
from pathlib import Path

from .algorithm import MultiPrototypeMultiLabelCosineClassifier
from .context import active, evidence_views, extract
from .datasets import ROOT, SYMPTOM2DISEASE_SOURCE, disease_name, medicine_labels
from .encoder import DEFAULT_MODEL, SentenceEncoder
from .safety import MedicationSafety, assess_urgency
from .schemas import Extraction, Prediction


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
        encoder = SentenceEncoder(os.getenv("MEDIQWIK_ENCODER", DEFAULT_MODEL),
                                  os.getenv("MEDIQWIK_ENCODER_REVISION"),
                                  os.getenv("MEDIQWIK_DEVICE", "cpu"))
        for task, model in models.items():
            if model.metadata["encoder"] != encoder.identity or model.metadata["task"] != task:
                raise ValueError(f"{task} artifact does not match the configured encoder or task")
        return cls(models, encoder)

    def info(self):
        return dict(algorithm="MPML-C", score_type="cosine_similarity",
                    embedding_model=self.encoder.identity["name"] if self.encoder else None,
                    model_version="1.0.0" if self.models else None,
                    models={task: model.metadata for task, model in self.models.items()})

    def classes(self, task):
        model = self.models.get(task)
        result = dict(status="available" if model else "model_unavailable",
                      supported=model.get_supported_classes() if model else [],
                      fitted=model.classes if model else [])
        if task == "disease" and "disease_contextual" in self.models:
            result["contextual_supported"] = self.models["disease_contextual"].get_supported_classes()
        return result

    @staticmethod
    def parse(patient):
        symptoms, groups, conflicts, reported = extract(patient)
        return Extraction(original_description=patient.symptom_text, extracted_symptoms=symptoms,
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
        diagnosed = sorted({disease_name(name) for name in
                            [*patient.existing_conditions, *reported["conditions"]]})
        response = Prediction(**parsed.model_dump(), status="completed", model=self.info(),
                              severity=urgency, existing_conditions=diagnosed,
                              disease_status="not_requested", medicine_status="not_requested",
                              sources=list(urgency.sources), warnings=list(parsed.conflicts))
        if urgency.level == "emergency":
            response.status = "emergency_referral"
            response.disease_status = response.medicine_status = "blocked_by_emergency_assessment"
            _, response.rejected_medicines, _ = self.safety.screen(patient, emergency=True)
            return response
        if task in {"both", "disease"}:
            response.disease_status = "insufficient_evidence" if "disease" in self.models else "model_unavailable"
        if task in {"both", "medicine"}:
            medicine = self.models.get("medicine")
            if medicine is None:
                response.medicine_status = "model_unavailable"
            elif not medicine.thresholds:
                response.medicine_status = "uncalibrated_model"
            else:
                response.medicine_status = "insufficient_evidence"
        if parsed.conflicts:
            if task in {"both", "disease"}:
                response.disease_status = "conflicting_input"
            if task in {"both", "medicine"}:
                response.medicine_status = "conflicting_input"
        elif task in {"both", "disease"}:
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
            for row in self._retrieve(route, views, patient.top_k):
                _, matched, index = views[row["group_index"]]
                label = row["label"]
                prototype_text = row["prototype"].get("text", "").casefold()
                contradicted = sorted({symptom["name"] for symptom in symptoms
                                      if symptom["assertion"] == "negated" and
                                      symptom["experiencer"] == "patient" and
                                      symptom["name"] in prototype_text})
                response.disease_predictions.append(dict(
                    disease=label, similarity_score=row["similarity_score"], score_type="cosine_similarity",
                    matched_symptoms=matched, matched_symptom_groups=[index] if index is not None else [],
                    matched_prototype={"id": row["prototype_id"], **{
                        key: value for key, value in row["prototype"].items() if key != "text"}},
                    supporting_evidence=matched, contradictory_evidence=contradicted,
                    status="existing_condition_match" if label in diagnosed else "candidate_for_review",
                    clinical_urgency=None, dataset_source=row["prototype"].get("source"),
                    model_version=model.metadata["model_version"], representation=route))
            if response.disease_predictions:
                response.disease_status = "candidates_for_review"
            by_group = {}
            for candidate in response.disease_predictions:
                if candidate["status"] != "candidate_for_review":
                    continue
                key = next(iter(candidate["matched_symptom_groups"]), None)
                by_group.setdefault(key, []).append(candidate["disease"])
            for group, labels in by_group.items():
                if len(labels) > 1:
                    response.differential_diagnosis_groups.append(
                        dict(symptom_group=group, alternative_candidates=labels))
            distinct = [(group, names) for group, names in by_group.items()
                        if group is not None and len(names) == 1]
            symptoms_by_group = {
                group: {symptoms[i]["name"] for i in groups[group]["symptom_indices"] if active(symptoms[i])}
                for group, _ in distinct}
            for position, (group, names) in enumerate(distinct):
                for other, other_names in distinct[position + 1:]:
                    if symptoms_by_group[group].isdisjoint(symptoms_by_group[other]):
                        response.potential_coexisting_conditions.append(
                            dict(candidates=names + other_names, evidence_groups=[group, other],
                                 status="distinct_evidence_requires_review"))
        if task in {"both", "medicine"}:
            candidates = []
            if not parsed.conflicts and urgency.level != "urgent_clinical_evaluation":
                views = evidence_views(patient.symptom_text, symptoms, groups)
                views.extend((disease_name(condition), [], None)
                             for condition in patient.reviewed_disease_candidates)
                for match in self._retrieve("medicine", views, patient.top_k):
                    item = self.catalog.get(match["prototype"].get("set_id"))
                    if item is None:
                        continue
                    candidates.append(item)
                    response.medicine_predictions.append(dict(
                        medicine=match["label"], similarity_score=match["similarity_score"],
                        matched_indication=item["indications"], label_url=item["label_url"],
                        score_type="cosine_similarity", status="indication_relevance_requires_review"))
                if candidates:
                    response.medicine_status = "pending_clinical_review"
            elif urgency.level == "urgent_clinical_evaluation":
                response.medicine_status = "deferred_for_clinical_evaluation"
            if candidates or patient.proposed_medications or len(patient.current_medications) > 1:
                (response.medicines_for_review, response.rejected_medicines,
                 response.drug_interactions) = self.safety.screen(patient, candidates, reported)
        disease_sources = {SYMPTOM2DISEASE_SOURCE if row["dataset_source"] == "Symptom2Disease"
                           else row["dataset_source"] for row in response.disease_predictions
                           if row["dataset_source"] == "Symptom2Disease"
                           or (row["dataset_source"] or "").startswith("https://")}
        response.sources = sorted(set(response.sources) | disease_sources |
                                  {row["label_url"] for row in response.medicine_predictions} |
                                  {row["source"] for row in response.drug_interactions if "source" in row})
        self._follow_up(patient, response)
        return response

    @staticmethod
    def _follow_up(patient, response):
        active_symptoms = [row for row in response.extracted_symptoms if active(row)]
        questions = {}
        if not active_symptoms:
            questions["current_symptoms"] = "What symptoms are you experiencing now?"
        if any(row["duration"] is None and row["duration_days"] is None for row in active_symptoms):
            if patient.duration_days is None:
                questions["duration"] = "When did each current symptom start?"
        if active_symptoms and any(row["onset"] in (None, "unknown") for row in active_symptoms):
            questions["onset"] = "Did the symptoms come on suddenly or gradually?"
        if active_symptoms and patient.progression in (None, "unknown") and not all(
                row["progression"] for row in active_symptoms):
            questions["progression"] = "Have the symptoms been getting worse, improving, or staying the same?"
        if response.conflicts:
            questions["conflicting_assertions"] = "Which of the conflicting symptoms are currently present?"
        if patient.proposed_medications:
            if not patient.current_medications:
                questions["current_medications"] = "Which medicines or supplements are you taking now?"
            if not patient.allergies:
                questions["allergies"] = "Have you had any medication allergies or reactions?"
        response.follow_up_questions = list(questions.values())
        response.missing_information = list(questions)
