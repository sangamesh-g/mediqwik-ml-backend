"""Train a decision model on BioMedBERT embeddings of synthetic examples."""
import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from model import ARTIFACTS, ROOT, SentenceEncoder

EXAMPLES = ROOT / 'data/decision_examples.jsonl'
VECTORS = ARTIFACTS / 'decision_vectors.npz'
WEIGHTS = ARTIFACTS / 'decision_model.npz'


def train():
    raw = EXAMPLES.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    labels = np.array([r['label'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    encoder = SentenceEncoder(ARTIFACTS / 'biomed_encoder')
    texts = [r['text'] for r in rows]
    vectors = np.vstack([encoder.embed(texts[i:i+32]) for i in range(0, len(texts), 32)])
    digest = hashlib.sha256(raw).hexdigest()
    np.savez_compressed(VECTORS, vectors=vectors.astype(np.float16), dataset_sha=digest)

    # Leave entire symptom families out to avoid paraphrase leakage.
    predictions = labels.copy()
    with threadpool_limits(limits=2):
        splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
        for train_index, test_index in splitter.split(vectors, labels, groups):
            model = LogisticRegression(C=3, max_iter=400).fit(vectors[train_index], labels[train_index])
            predictions[test_index] = model.predict(vectors[test_index])
        model = LogisticRegression(C=3, max_iter=400).fit(vectors, labels)
    np.savez_compressed(WEIGHTS, labels=model.classes_.astype(str), weights=model.coef_, bias=model.intercept_,
                        dataset_sha=digest)
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    (ARTIFACTS / 'decision_evaluation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    train()
