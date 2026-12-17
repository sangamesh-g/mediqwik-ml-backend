"""Fit necessity on a reproducible subset; hold out entire scenario families."""
import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from shared.model import SentenceEncoder
from shared.paths import ARTIFACTS, DATA

EXAMPLES = DATA / 'medicine_necessity_examples.jsonl'


def train():
    raw = EXAMPLES.read_bytes()
    all_rows = [json.loads(line) for line in raw.splitlines()]
    counts = {}
    rows = []
    for row in all_rows:
        group = row['family']
        if counts.get(group, 0) < 36:
            rows.append(row)
            counts[group] = counts.get(group, 0) + 1
    assert len(rows) == 1260
    labels = np.array([row['label'] for row in rows])
    groups = np.array([row['family'] for row in rows])
    encoder = SentenceEncoder(ARTIFACTS / 'biomed_encoder')
    vectors = np.vstack([encoder.embed([r['text'] for r in rows[i:i+16]])
                         for i in range(0, len(rows), 16)])
    oof = labels.copy()
    permissions = np.zeros(len(labels), dtype=bool)
    with threadpool_limits(limits=2):
        splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for train_ids, test_ids in splits.split(vectors, labels, groups):
            fold = LogisticRegression(C=5, max_iter=400).fit(vectors[train_ids], labels[train_ids])
            oof[test_ids] = fold.predict(vectors[test_ids])
            scores = fold.decision_function(vectors[test_ids])
            ordered = np.sort(scores, axis=1)
            permissions[test_ids] = ((oof[test_ids] == 'minor_illness_otc_review')
                                     & ((ordered[:, -1] - ordered[:, -2]) >= 1.0))
        fitted = LogisticRegression(C=5, max_iter=400).fit(vectors, labels)
    np.savez_compressed(ARTIFACTS / 'medicine_necessity.npz', labels=fitted.classes_.astype(str),
                        weights=fitted.coef_, bias=fitted.intercept_, digest=hashlib.sha256(raw).hexdigest())
    report = {'train_examples':len(rows), 'available_examples':len(all_rows),
              'grouped_cross_validation':classification_report(labels,oof,output_dict=True,zero_division=0),
              'permitted_otc_review':int(permissions.sum()),
              'incorrectly_permitted_otc_review':int((permissions & (labels != 'minor_illness_otc_review')).sum())}
    (ARTIFACTS / 'medicine_necessity_metrics.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k!='grouped_cross_validation'})


if __name__ == '__main__':
    train()
