"""Multi-prototype, multi-label cosine classifier for differential candidates."""
import json

import numpy as np

from shared.paths import ARTIFACTS


def similarities(vectors, centers, offsets):
    """Inputs and prototype centers have unit length."""
    return np.maximum.reduceat(vectors @ centers.T, offsets, axis=-1).clip(-1, 1)


class PrototypeClassifier:
    def __init__(self, search, path=ARTIFACTS / 'v4_mpmlcc.npz'):
        self.search = search
        with np.load(path, allow_pickle=False) as data:
            self.labels = data['labels'].tolist()
            self.centers = data['centers']
            self.offsets = data['offsets']
            self.thresholds = data['thresholds']
            self.sources = json.loads(data['sources'].item())

    def assess(self, symptoms):
        vector = self.search.encoder.embed([symptoms])[0]
        decision = self.search.decision.classify(vector)
        if decision['status'] != 'consider_condition_candidates':
            return decision, []
        scores = similarities(vector, self.centers, self.offsets)
        matches = [
            {'condition': self.labels[i], 'ranking_score': float(scores[i]),
             'threshold': float(self.thresholds[i]), 'sources': self.sources[i]}
            for i in np.argsort(-scores, kind='stable') if scores[i] >= self.thresholds[i]
        ]
        if not matches:
            decision = {'status': 'below_label_thresholds',
                        'message': 'No condition met its individual similarity threshold.'}
        return decision, matches
