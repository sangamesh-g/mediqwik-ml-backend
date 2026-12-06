import json
import re

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from threadpoolctl import threadpool_limits

from model import ARTIFACTS, ENCODER_REVISION, ROOT, PrototypeClassifier, SentenceEncoder, normalize


def read_split(name, seen):
    texts, targets = [], []
    with (ROOT / 'data' / f'gretel_{name}.jsonl').open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            text = row['input_text']
            key = ' '.join(re.findall(r'\w+', text.casefold()))
            if key in seen:
                continue
            seen.add(key)
            texts.append(text)
            targets.append([row['output_text'].strip().casefold()])
    return texts, targets


def fit_prototypes(vectors, targets, labels, count):
    centers = []
    with threadpool_limits(limits=2):
        for membership in targets.T:
            positives = vectors[membership]
            if len(positives) < count:
                raise ValueError('A label has fewer examples than requested prototypes')
            fit = KMeans(n_clusters=count, n_init=5, random_state=42).fit(positives)
            centers.append(normalize(fit.cluster_centers_))
    return PrototypeClassifier(np.asarray(labels, dtype=str), np.stack(centers))


def ranking_metrics(classifier, vectors, targets):
    ranks = np.argsort(-classifier.scores(vectors), axis=1, kind='stable')
    references = targets.argmax(axis=1)
    return {
        'cases': len(vectors),
        'top1': float((ranks[:, 0] == references).mean()),
        'top3': float((ranks[:, :3] == references[:, None]).any(axis=1).mean()),
        'macro_f1': float(f1_score(references, ranks[:, 0], average='macro')),
    }


def embed_batches(encoder, texts):
    return np.concatenate([encoder.embed(texts[start:start + 32]) for start in range(0, len(texts), 32)])


def main():
    seen = set()
    train_texts, train_targets = read_split('train', seen)
    test_texts, test_targets = read_split('test', seen)
    labels = MultiLabelBinarizer()
    train_targets = labels.fit_transform(train_targets).astype(bool)
    test_targets = labels.transform(test_targets).astype(bool)
    encoder = SentenceEncoder()
    train_vectors = embed_batches(encoder, train_texts)
    test_vectors = embed_batches(encoder, test_texts)
    x_fit, x_valid, y_fit, y_valid = train_test_split(
        train_vectors, train_targets, test_size=0.25, stratify=train_targets.argmax(axis=1), random_state=42)
    validation = {count: ranking_metrics(fit_prototypes(x_fit, y_fit, labels.classes_, count), x_valid, y_valid)
                  for count in (1, 2, 4, 6)}
    selected = max((2, 4, 6), key=lambda count: validation[count]['top1'])
    model = fit_prototypes(train_vectors, train_targets, labels.classes_, selected)
    baseline = fit_prototypes(train_vectors, train_targets, labels.classes_, 1)
    np.savez_compressed(ARTIFACTS / 'prototypes.npz', labels=model.labels, prototypes=model.prototypes,
                        encoder_revision=ENCODER_REVISION)
    np.savez_compressed(ARTIFACTS / 'benchmark_embeddings.npz', train=train_vectors, test=test_vectors,
                        train_targets=train_targets, test_targets=test_targets, labels=model.labels)
    probes = [
        'Burning when urinating, frequent urge and lower abdominal pressure.',
        'Sneezing, runny nose and itchy watery eyes after dust exposure.',
        'I am thirsty all the time, urinating often, and losing weight without trying.',
        'I have not been thirsty and am not urinating more than usual.',
        'I twisted my ankle while running and it is swollen.',
    ]
    report = {
        'validation': validation, 'prototypes_per_label': selected,
        'baseline_test': ranking_metrics(baseline, test_vectors, test_targets),
        'embedding_test': ranking_metrics(model, test_vectors, test_targets),
        'probe_rankings': dict(zip(probes, [result[:3] for result in model.rank(encoder.embed(probes))])),
    }
    output = json.dumps(report, indent=2)
    (ARTIFACTS / 'evaluation.json').write_text(output + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
