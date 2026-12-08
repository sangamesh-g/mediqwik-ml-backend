import json

import numpy as np

from model import ROOT

WARNING_SECTIONS = (
    'do_not_use', 'ask_doctor', 'ask_doctor_or_pharmacist', 'warnings',
    'pregnancy_or_breast_feeding', 'drug_interactions', 'contraindications',
)


class MedicineLookup:
    def __init__(self, encoder):
        path = ROOT / 'data' / 'otc_lookup_catalog.json'
        self.records = json.loads(path.read_text(encoding='utf-8'))
        self.uses = encoder.embed([' '.join(row['indications_and_usage']) for row in self.records])
        self.warnings = [
            [(section, passage) for section in WARNING_SECTIONS for passage in row.get(section, [])]
            for row in self.records
        ]
        self.warning_vectors = [encoder.embed([text for _, text in warnings]) for warnings in self.warnings]

    def rank(self, symptom_vector, history_vectors, limit):
        scores = self.uses @ symptom_vector
        results = []
        for index in np.argsort(-scores, kind='stable')[:limit]:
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
                'medicine': row['product'], 'confidence': float(scores[index]), 'label_url': row['label_url'],
                'warnings': [{'section': section, 'text': text} for section, text in warnings],
                'history_warning_matches': [{'section': section, 'text': text, 'confidence': score}
                                            for (section, text), score in matches.items()],
            })
        return results
