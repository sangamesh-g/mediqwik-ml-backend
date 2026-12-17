"""Evidence decisions trained from synthetic patient-description examples."""
import hashlib
import json

import numpy as np
from qdrant_client import models
from shared.paths import ARTIFACTS, DATA


MESSAGES = {
    'possible_everyday_response': 'The description resembles a possible everyday response. Whether the symptoms are harmless remains uncertain.',
    'insufficient_specificity': 'The description is too nonspecific to show a disease candidate. Add when symptoms started, how severe they are, and any other symptoms.',
    'consider_condition_candidates': 'These are condition references to discuss with a clinician. A diagnosis may require an exam or testing.',
    'escalate_review': 'The description resembles an emergency scenario. Seek emergency medical help now.',
}


class EvidenceDecision:
    def __init__(self, client, *, index_examples=True):
        self.client = client
        raw = (DATA / 'decision_examples.jsonl').read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.splitlines()]
        with np.load(ARTIFACTS / 'decision_model.npz', allow_pickle=False) as model:
            if model['dataset_sha'].item() != digest:
                raise ValueError('Evidence examples changed. Run python -m v2.training.train_decision.')
            self.labels = model['labels']
            self.weights = model['weights']
            self.bias = model['bias']
        if not index_examples:
            return
        with np.load(ARTIFACTS / 'decision_vectors.npz', allow_pickle=False) as archive:
            if archive['dataset_sha'].item() != digest:
                raise ValueError('Evidence vectors are out of date. Run python -m v2.training.train_decision.')
            vectors = archive['vectors']
        self.collection = 'decisions_' + hashlib.sha256(vectors.tobytes()).hexdigest()[:16]
        if not client.collection_exists(self.collection):
            client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=768, distance=models.Distance.COSINE))
        if client.count(self.collection).count != len(rows):
            for start in range(0, len(rows), 128):
                end = min(start + 128, len(rows))
                client.upsert(self.collection, models.Batch(ids=list(range(start, end)),
                              vectors=vectors[start:end].tolist(), payloads=rows[start:end]), wait=True)

    def classify(self, vector):
        scores = self.weights @ vector + self.bias
        label = str(self.labels[scores.argmax()])
        return {'status': label, 'message': MESSAGES[label]}
