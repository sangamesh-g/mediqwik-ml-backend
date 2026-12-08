import json

import numpy as np

from model import ROOT

# Initial retrieval cutoff from local smoke probes. It is not a calibrated confidence threshold.
MIN_LABEL_SIMILARITY = 0.50

WARNING_SECTIONS = (
    'do_not_use', 'ask_doctor', 'ask_doctor_or_pharmacist', 'warnings',
    'pregnancy_or_breast_feeding', 'drug_interactions', 'contraindications',
)


class MedicineLookup:
    def __init__(self, encoder):
        path = ROOT / 'data' / 'otc_labels.json'
        self.records = json.loads(path.read_text(encoding='utf-8'))
        # Index only source-verified treatment targets. Other label text can
        # describe causes, populations or preparation instructions.
        spans = json.loads((ROOT / 'data/label_passages.json').read_text())
        self.records = [row for row in self.records if row['set_id'] in spans]
        self.passages = [spans[row['set_id']] for row in self.records]
        for row, passages in zip(self.records, self.passages):
            if not all(p in ' '.join(row['indications_and_usage']) for p in passages):
                raise ValueError(f"Stale indication excerpts for {row['set_id']}")
        self.uses = [encoder.embed(passages) for passages in self.passages]
        self.warnings = [
            [(section, passage) for section in WARNING_SECTIONS for passage in row.get(section, [])]
            for row in self.records
        ]
        self.warning_vectors = [encoder.embed([text for _, text in warnings]) for warnings in self.warnings]

    def rank(self, symptom_vector, history_vectors, limit):
        passage_scores = [vectors @ symptom_vector for vectors in self.uses]
        scores = np.array([values.max() for values in passage_scores])
        results = []
        eligible = np.flatnonzero(scores >= MIN_LABEL_SIMILARITY)
        ranked = eligible[np.argsort(-scores[eligible], kind='stable')][:limit]
        for index in ranked:
            row = self.records[index]
            warnings = self.warnings[index]
            matches = {}
            for vector in history_vectors:
                match_scores = self.warning_vectors[index] @ vector
                best = int(match_scores.argmax())
                section, text = warnings[best]
                score = max(float(match_scores[best]), matches.get((section, text), -1.0))
                matches[section, text] = score
            results.append({
                'matched_passage': self.passages[index][int(passage_scores[index].argmax())],
                'indications_and_usage': row['indications_and_usage'],
                'medicine': row['product'], 'confidence': float(scores[index]), 'label_url': row['label_url'],
                'warnings': [{'section': section, 'text': text} for section, text in warnings],
                'history_warning_matches': [{'section': section, 'text': text, 'confidence': score}
                                            for (section, text), score in matches.items()],
            })
        return results
