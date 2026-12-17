"""Offline selective classification on the research prototype scores."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from shared.model import SentenceEncoder
from shared.paths import ARTIFACTS
from .baseline import normalize, sample_test
from .candidate_experiment import batches, prototypes, train_sample
from .download import CACHE
from .schema import Case


def summarize(probability, correct, threshold):
    kept = probability >= threshold
    return {'threshold':float(threshold), 'coverage':float(kept.mean()), 'count':int(kept.sum()),
            'selective_error':float(1-correct[kept].mean()) if kept.any() else None}


def run(out: Path) -> None:
    baseline = json.loads((out/'baseline_report.json').read_bytes())
    validation = out/'cases-validation.jsonl'
    test_path = out/'cases-test.jsonl'
    held_out = {Case.model_validate_json(line).group_id
                for path in (validation,test_path) for line in path.read_text(encoding='utf-8').splitlines()}
    training = train_sample(out/'cases-train.jsonl',held_out,8)
    encoder = SentenceEncoder(ARTIFACTS/'biomed_encoder')
    labels, centers, offsets = prototypes(training,batches(encoder,[c.presentation for c in training]))
    labels = np.array(labels)

    def features(cases):
        vectors=batches(encoder,[c.presentation for c in cases])
        scores=np.maximum.reduceat(vectors@centers.T,offsets,axis=1)
        order=np.argsort(-scores,axis=1,kind='stable')
        indices=np.arange(len(cases))
        top=scores[indices,order[:,0]]
        second=scores[indices,order[:,1]]
        targets=np.array([normalize(c.diagnosis.name) for c in cases])
        return np.column_stack((top,top-second)), (labels[order[:,0]]==targets).astype(int)

    val_x,val_y=features(sample_test(validation,4))
    fit_i,tune_i=train_test_split(np.arange(len(val_y)),test_size=.5,random_state=42,stratify=val_y)
    confidence=LogisticRegression().fit(val_x[fit_i],val_y[fit_i])
    tune=confidence.predict_proba(val_x[tune_i])[:,1]
    candidates=[summarize(tune,val_y[tune_i],t) for t in np.unique(tune)]
    # Choose a research operating point on validation only. A small or
    # inaccurate accepted set is not considered an acceptable fit.
    selected=next((r for r in candidates if r['count']>=10 and r['selective_error']<=.25),None)
    x,y=features(sample_test(test_path,baseline['per_class_cap']))
    score=confidence.predict_proba(x)[:,1]
    report={'n_test':len(y),'n_validation':len(val_y),'brier_correct_top1':brier_score_loss(y,score),
            'validation_operating_point':selected,
            'test_operating_point':summarize(score,y,selected['threshold']) if selected else None,
            'test_risk_coverage':[summarize(score,y,t) for t in np.linspace(0,1,11)],
            'scope':'This estimates exact top-1 correctness for labelled benchmark cases. No clinical probability or false-reassurance claim.'}
    (out/'selective_ablation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Selective classifier tested on',len(y),'cases; chosen validation point:',selected,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=CACHE)
    args=parser.parse_args()
    run(args.out)
