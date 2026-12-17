"""Fit v2 urgency with explicit insufficient-context examples."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, log_loss
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from shared.model import ResearchClassifier, SentenceEncoder
from shared.paths import ARTIFACTS, DATA
from .build_decision_examples import FAMILIES, SOURCED_FAMILIES

UNKNOWN = 'Insufficient context'


def synthetic_examples():
    rows = []
    for group, texts in FAMILIES['insufficient_specificity']:
        for text in texts:
            for frame in ('{}', '{}.', 'I am experiencing {}.', 'Can you help with {}?'):
                rows.append({'text': frame.format(text), 'label': UNKNOWN, 'group': group,
                             'synthetic': True, 'source': 'Mediqwik authored symptom-only inputs'})
    for group, (source, texts) in SOURCED_FAMILIES.items():
        for text in texts:
            for frame in ('{}', '{}.', 'Here is what is happening: {}.'):
                rows.append({'text': frame.format(text), 'label': 'Urgent', 'group': group,
                             'synthetic': True, 'source': source})
    return rows


def train():
    old = ResearchClassifier('urgency')
    source = pd.read_parquet(DATA / 'router.parquet')
    source['label'] = source.assistant.str.extract(
        r'(?i)urgency\W+(Emergency|Urgent|Routine)\s*$', expand=False).str.title()
    source = source.dropna(subset=['label']).copy()
    source['key'] = source.user.str.lower().str.replace(r'\W+', ' ', regex=True).str.strip()
    source = source.drop_duplicates(['key', 'label'])
    source = source[~source.key.duplicated(keep=False)].sample(frac=1, random_state=42).groupby('label').head(800)
    examples = synthetic_examples()
    (DATA / 'urgency_supplement.jsonl').write_text(
        ''.join(json.dumps(item) + '\n' for item in examples), encoding='utf-8')
    encoder = SentenceEncoder()

    def embed(texts):
        return np.vstack([encoder.embed(texts[start:start+32]) for start in range(0, len(texts), 32)])

    ordinary = embed(source.user.tolist())
    ordinary_y = source.label.to_numpy(dtype=str)
    added = embed([r['text'] for r in examples])
    added_y = np.array([r['label'] for r in examples])
    train_ids, rest = train_test_split(np.arange(len(ordinary)), stratify=ordinary_y, test_size=.4, random_state=42)
    val_ids, test_ids = train_test_split(rest, stratify=ordinary_y[rest], test_size=.5, random_state=43)
    held_out = np.array([r['group'] in ('generic', 'fever and focal abdominal pain') for r in examples])
    x = np.vstack([ordinary[train_ids], added[~held_out]])
    y = np.concatenate([ordinary_y[train_ids], added_y[~held_out]])
    weights = np.concatenate([np.ones(len(train_ids)), np.full((~held_out).sum(), 3.0)])
    with threadpool_limits(limits=2):
        model = LogisticRegression(C=10, max_iter=400).fit(x, y, sample_weight=weights)
    classes = model.classes_.astype(str)
    val_x = np.vstack([ordinary[val_ids], added[held_out]])
    val_y = np.concatenate([ordinary_y[val_ids], added_y[held_out]])
    val_scores = model.decision_function(val_x)

    def probabilities(scores, temp):
        exp = np.exp((scores - scores.max(axis=1, keepdims=True)) / temp)
        return exp / exp.sum(axis=1, keepdims=True)

    temp = min(np.geomspace(.1, 5, 50), key=lambda t: log_loss(val_y, probabilities(val_scores,t), labels=classes))
    np.savez_compressed(ARTIFACTS / 'urgency_v2_research.npz', classes=classes, method='linear',
                        weights=model.coef_.astype('f'), bias=model.intercept_.astype('f'),
                        centers=np.zeros((len(classes), ordinary.shape[1]), dtype='f'),
                        counts=np.ones(len(classes), dtype=int), temperature=temp)
    old_predictions = [old.rank(row)[0][0] for row in ordinary[test_ids]]
    report = {
        'source_train_cases':len(train_ids), 'source_test_cases':len(test_ids),
        'supplement_examples':len(examples), 'supplement_fit_examples':int((~held_out).sum()),
        'source_test_previous':classification_report(ordinary_y[test_ids],old_predictions,output_dict=True,zero_division=0),
        'source_test_retrained':classification_report(ordinary_y[test_ids],model.predict(ordinary[test_ids]),
                                                       output_dict=True,zero_division=0),
        'held_out_synthetic_families_for_calibration':['generic','fever and focal abdominal pain'],
    }
    (ARTIFACTS / 'urgency_v2_evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Source test accuracy', report['source_test_previous']['accuracy'],
          '->', report['source_test_retrained']['accuracy'], flush=True)


if __name__ == '__main__':
    train()
