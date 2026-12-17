"""Medication necessity, indication retrieval and conservative label validation."""
from hashlib import sha256
import json
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field, StringConstraints
from qdrant_client import models
from shared.paths import ARTIFACTS, DATA


WARNING_SECTIONS = (
    'do_not_use', 'ask_doctor', 'ask_doctor_or_pharmacist', 'warnings',
    'pregnancy_or_breast_feeding', 'drug_interactions', 'contraindications',
)
TERM = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
OTC_MARGIN = 1.0
SAFETY_FIELDS = ('age', 'duration_days', 'mild_and_stable', 'pregnant_or_breastfeeding',
                 'daily_alcohol_drinks', 'allergies', 'current_medications', 'conditions')


class MedicationContext(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    indication: TERM | None = Field(
        default=None, description='Optional hint. OTC results require agreement with a reviewed indication.',
    )
    duration_days: float | None = Field(default=None, ge=0, le=365)
    mild_and_stable: bool | None = None
    pregnant_or_breastfeeding: bool | None = None
    daily_alcohol_drinks: int | None = Field(default=None, ge=0)
    allergies: list[TERM] | None = Field(default=None, max_length=50)
    current_medications: list[TERM] | None = Field(default=None, max_length=50)
    conditions: list[TERM] | None = Field(default=None, max_length=50)


class MedicineAssessment:
    def __init__(self, search):
        self.encoder = search.encoder
        self.reranker = search.reranker
        self.client = search.client
        raw = (DATA / 'medicine_label_references.json').read_bytes()
        self.catalog = json.loads(raw)
        examples = DATA / 'medicine_necessity_examples.jsonl'
        with np.load(ARTIFACTS / 'medicine_necessity.npz', allow_pickle=False) as model:
            if sha256(examples.read_bytes()).hexdigest() != model['digest'].item():
                raise ValueError('Medication necessity examples changed. Run python -m v2.training.train_medicine_necessity.')
            self.labels = model['labels']
            self.weights = model['weights']
            self.bias = model['bias']
        self.collection = 'medicine_labels_' + sha256(raw).hexdigest()[:16]
        passages = [(row, key, excerpt) for row in self.catalog['labels']
                    for key, excerpt in row['reviewed_indications'].items()]
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE))
        if self.client.count(self.collection).count != len(passages):
            documents = [f"{row['ingredient']}: temporary relief of {excerpt}" for row, _, excerpt in passages]
            self.client.upsert(self.collection, models.Batch(
                ids=list(range(len(passages))), vectors=self.encoder.embed(documents).tolist(),
                payloads=[{'catalog_index': self.catalog['labels'].index(row), 'indication': key,
                           'excerpt': excerpt, 'document': document}
                          for (row, key, excerpt), document in zip(passages, documents)]))

    def assess(self, symptoms, context, medical_history, limit, urgent):
        if urgent:
            return self.result('urgent_review')
        vector = self.encoder.embed([symptoms])[0]
        scores = self.weights @ vector + self.bias
        ordered = np.argsort(scores)
        decision = str(self.labels[ordered[-1]])
        if decision != 'minor_illness_otc_review':
            result = self.result(decision, necessity=decision)
            if (decision == 'self_care' and context and context.indication == 'cold_symptoms'
                    and all(value is not None for value in context.model_dump().values())
                    and context.mild_and_stable and not self.safety_blocks(context, medical_history)):
                result['self_care_sources'] = self.catalog['self_care_sources']
            return result
        if scores[ordered[-1]] - scores[ordered[-2]] < OTC_MARGIN:
            return self.result('insufficient_information', necessity=decision)
        missing = [field for field in SAFETY_FIELDS if context is None or getattr(context, field) is None]
        if missing:
            result = self.result('incomplete_safety_context', necessity=decision)
            result['medicine_missing_context'] = missing
            return result
        if not context.mild_and_stable:
            return self.result('needs_clinical_review', necessity=decision)

        blocked = self.safety_blocks(context, medical_history)
        if blocked:
            return self.result('safety_review_required', reasons=blocked, necessity=decision)
        eligible = self.client.query_points(
            self.collection, query=vector.tolist(), limit=16,
        ).points
        if not eligible:
            return self.result('no_supported_indication', necessity=decision)
        pairs = [(symptoms, hit.payload['document']) for hit in eligible]
        logits = self.reranker.infer(pairs, 'logits')[0].reshape(-1)
        matched_indication = eligible[int(logits.argmax())].payload['indication']
        if context.indication is not None and matched_indication != context.indication:
            return self.result('indication_not_supported_by_retrieval', necessity=decision)
        references = []
        seen = set()
        for index in np.argsort(-logits):
            hit = eligible[index]
            if hit.payload['indication'] != matched_indication:
                continue
            row = self.catalog['labels'][hit.payload['catalog_index']]
            if row['set_id'] in seen:
                continue
            seen.add(row['set_id'])
            references.append({
                'medicine': row['product'],
                'matched_passage': hit.payload['excerpt'],
                'indications_and_usage': row['indications_and_usage'],
                'relevance_score': float(logits[index]),
                'cosine_similarity': float(hit.score),
                'label_url': row['label_url'],
                'warnings': [{'section': key, 'text': text} for key in WARNING_SECTIONS
                             for text in row.get(key, [])],
                'history_warning_matches': [],
                'source': {'label': 'DailyMed', 'structured_label': 'openFDA',
                           'set_id': row['set_id'], 'effective_time': row['effective_time']},
            })
        result = self.result('otc_label_reference', references[:limit], necessity=decision)
        result['medicine_matched_indication'] = matched_indication
        return result

    @staticmethod
    def safety_blocks(context, medical_history):
        # The reviewed catalog is limited to the acetaminophen label. All
        # unreviewed contexts require a pharmacist, including other medicines.
        reasons = []
        if context.age is not None and not 18 <= context.age < 65:
            reasons.append('age_outside_reviewed_scope')
        if context.duration_days is not None and context.duration_days > 2:
            reasons.append('duration_outside_reviewed_scope')
        if context.pregnant_or_breastfeeding:
            reasons.append('pregnancy_or_breastfeeding')
        if context.daily_alcohol_drinks is not None and context.daily_alcohol_drinks >= 3:
            reasons.append('label_alcohol_warning')
        if context.allergies:
            reasons.append('allergy_requires_ingredient_review')
        conditions = (context.conditions or []) + medical_history
        if conditions:
            reasons.append('medical_history_requires_review')
            if any(term in ' '.join(conditions).casefold() for term in ('liver disease', 'cirrhosis', 'hepatic')):
                reasons.append('label_liver_disease_warning')
        if context.current_medications:
            normalized = ' '.join(context.current_medications).casefold()
            if any(name in normalized for name in ('warfarin', 'coumadin', 'jantoven')):
                reasons.append('label_warfarin_interaction')
            if any(name in normalized for name in ('acetaminophen', 'paracetamol', 'tylenol', 'apap')):
                reasons.append('possible_duplicate_active_ingredient')
            reasons.append('other_drugs_require_interaction_review')
        return reasons

    def result(self, status, references=None, reasons=None, necessity=None):
        return {
            'medicine_lookup_status': status,
            'medication_necessity': necessity,
            'medicine_lookup_withheld': status != 'otc_label_reference',
            'medicine_reference_only': True,
            'medicine_score_type': 'cross_encoder_relevance_logit',
            'medicine_safety_reasons': reasons or [],
            'medicine_missing_context': [],
            'medicine_matched_indication': None,
            'medicine_lookup_message': (
                'The symptoms matched the OTC review category. Provide the missing safety details '
                'to check for a symptom-relief label.' if status == 'incomplete_safety_context' else None
            ),
            'medicines': references or [],
            'self_care_sources': [],
        }
