"""Fit V4 from the normalized, group-separated research splits."""
import json
from hashlib import sha256

import numpy as np
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support

from shared.model import SentenceEncoder
from shared.paths import ARTIFACTS, RESEARCH_DATA
from v3.research.baseline import normalize, sample_test
from v3.research.candidate_experiment import batches, train_sample

DATA = RESEARCH_DATA / 'v3'


def embeddings(encoder, rows):
    texts = [row.presentation for row in rows]
    key = sha256(json.dumps(texts).encode())
    for name in ('model.onnx.gz', 'tokenizer.json'):
        key.update(sha256((ARTIFACTS / 'biomed_encoder' / name).read_bytes()).digest())
    cache = DATA / f'v4-{key.hexdigest()}.npy'
    if not cache.exists():
        np.save(cache, batches(encoder, texts))
    return np.load(cache)


def prepare():
    validation = sample_test(DATA / 'cases-validation.jsonl', 10)
    test = sample_test(DATA / 'cases-test.jsonl', 4)
    held_out = set()
    for split in ('validation', 'test'):
        with (DATA / f'cases-{split}.jsonl').open(encoding='utf-8') as stream:
            groups = {json.loads(line)['group_id'] for line in stream}
        if groups & held_out:
            raise ValueError('Validation and test groups overlap')
        held_out.update(groups)
    train = train_sample(DATA / 'cases-train.jsonl', held_out, 12)
    encoder = SentenceEncoder(ARTIFACTS / 'biomed_encoder')
    for rows in (train, validation, test):
        print(rows[0].split, len(rows), flush=True)
        yield rows, embeddings(encoder, rows)

def targets(rows):
    return [{normalize(row.diagnosis.name)} | {
        normalize(item.name) for item in row.differential if (item.source_weight or 0) > 0
    } for row in rows]


def fit_threshold(scores, truth):
    if not truth.any():
        return 2.0  # Disable labels with no validation support.
    precision, recall, cutoffs = precision_recall_curve(truth, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return cutoffs[np.flatnonzero(f1[:-1] == f1[:-1].max())[-1]]


def train_model():
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    from shared.model import normalize as unit
    from v4.classifier import similarities

    (train, vectors), (validation, val_vectors), (test, test_vectors) = prepare()
    memberships = targets(train)
    labels = sorted(set.union(*memberships))
    centers, offsets, sources = [], [], []
    with threadpool_limits(limits=1):
        for label in labels:
            indices = [i for i, group in enumerate(memberships) if label in group]
            sources.append(sorted({train[i].source for i in indices}))
            offsets.append(len(centers))
            weights = [1.0 if normalize(train[i].diagnosis.name) == label else 0.25 for i in indices]
            model = KMeans(n_clusters=min(3, len(indices)), random_state=26, n_init=5)
            model.fit(vectors[indices], sample_weight=weights)
            centers.extend(unit(model.cluster_centers_))
    centers = np.asarray(centers)
    offsets = np.asarray(offsets)

    def truth(rows):
        return np.array([[label in group for label in labels] for group in targets(rows)])

    scores = similarities(val_vectors, centers, offsets)
    thresholds = np.array([fit_threshold(s, t) for s, t in zip(scores.T, truth(validation).T)])
    predicted = similarities(test_vectors, centers, offsets) >= thresholds
    expected = truth(test)
    report = dict(train=len(train), validation=len(validation), test=len(test), labels=len(labels),
                  disabled=[name for name, threshold in zip(labels, thresholds) if threshold > 1],
                  prototypes=len(centers), mean_candidates=float(predicted.sum(axis=1).mean()),
                  empty=int((~predicted.any(axis=1)).sum()), multiple=int((predicted.sum(axis=1)>1).sum()),
                  unseen_test_labels=sorted(set.union(*targets(test)) - set(labels)))
    for average in ('micro', 'macro'):
        p, r, f, _ = precision_recall_fscore_support(expected, predicted, average=average, zero_division=0)
        report[average] = dict(precision=float(p), recall=float(r), f1=float(f))
    np.savez_compressed(ARTIFACTS / 'v4_mpmlcc.npz', labels=labels, centers=centers,
                        offsets=offsets, thresholds=thresholds, sources=json.dumps(sources))
    output = json.dumps(report, indent=2)
    (ARTIFACTS / 'v4_evaluation.json').write_text(output + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    train_model()
