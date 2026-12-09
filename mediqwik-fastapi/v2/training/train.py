"""Train research classifiers from the pinned local parquet datasets."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, log_loss
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from shared.model import SentenceEncoder, normalize
from shared.paths import ARTIFACTS, DATA


def encode(texts):
    return np.vstack([encoder.embed(texts[i:i+32]) for i in range(0, len(texts), 32)])


def fit(name, x, labels):
    indices = np.arange(len(labels))
    train, rest = train_test_split(indices, stratify=labels, test_size=.4, random_state=42)
    val, test = train_test_split(rest, stratify=labels[rest], test_size=.5, random_state=43)
    model = LogisticRegression(C=10, max_iter=400).fit(x[train], labels[train])
    classes = model.classes_
    centers = []
    for c in classes:
        rows = x[train][labels[train] == c]
        centers.append(normalize(MiniBatchKMeans(n_clusters=min(6,len(rows)), random_state=42,
                                                  n_init=3).fit(rows).cluster_centers_))
    def proto(ids):
        return np.column_stack([(x[ids] @ v.T).max(axis=1) for v in centers])
    def metric(scores, ids):
        return balanced_accuracy_score(labels[ids], classes[scores.argmax(axis=1)])
    methods = {'prototype': proto(val), 'linear': model.decision_function(x[val])}
    quality = {k:float(metric(v,val)) for k,v in methods.items()}
    method = max(quality,key=quality.get)
    def probabilities(scores,t):
        a=np.exp((scores-scores.max(axis=1,keepdims=True))/t)
        return a/a.sum(axis=1,keepdims=True)
    temp = min(np.geomspace(.015,3,45), key=lambda t:log_loss(labels[val], probabilities(methods[method],t),labels=classes))
    scores = proto(test) if method=='prototype' else model.decision_function(x[test])
    pred=classes[scores.argmax(axis=1)]
    np.savez_compressed(ARTIFACTS/f'{name}_research.npz',classes=classes.astype(str),method=method,
                        weights=model.coef_.astype('f'),bias=model.intercept_.astype('f'),
                        centers=np.vstack(centers),counts=[len(v) for v in centers],temperature=temp)
    return dict(validation_balanced_accuracy=quality,selected=method,split_counts=list(map(len,(train,val,test))),
                test_accuracy=accuracy_score(labels[test],pred),test_balanced_accuracy=metric(scores,test),
                test_log_loss=log_loss(labels[test], probabilities(scores,temp),labels=classes),
                urgency_metrics=classification_report(labels[test],pred,output_dict=True) if name=='urgency' else None)


if __name__=='__main__':
    encoder=SentenceEncoder()
    d=pd.read_parquet(DATA / 'diagnosis.parquet')
    s=d.text.str.extract(r'(?i)^Patient reported these symptoms:\s*(.*?)\.\s*based on these symptoms',expand=False)
    d['parts']=s.dropna().map(lambda t:tuple(sorted(set(w.strip().lower() for w in re.split(r'\s*,\s*| and (?=[^,]*$)',t.removesuffix(' may indicate').strip()) if w.strip()))))
    d=d.dropna(subset=['parts']).drop_duplicates(['parts','diagnosis'])
    d=d[~d.parts.duplicated(keep=False)].sample(frac=1,random_state=42)
    d=d.groupby('diagnosis').head(100)
    d=d[d.groupby('diagnosis').diagnosis.transform('size')>=15]
    terms=sorted(set(term for parts in d.parts for term in parts))
    vectors=dict(zip(terms,encode(terms)))
    x=normalize(np.stack([np.mean([vectors[w] for w in parts],axis=0) for parts in d.parts]))
    with threadpool_limits(limits=2):
        report={'disease':fit('disease',x,d.diagnosis.to_numpy(dtype=str))}
    u=pd.read_parquet(DATA / 'router.parquet')
    u['label']=u.assistant.str.extract(r'(?i)urgency\W+(Emergency|Urgent|Routine)\s*$',expand=False).str.title()
    u=u.dropna().copy()
    u['key']=u.user.str.lower().str.replace(r'\W+',' ',regex=True).str.strip()
    u=u.drop_duplicates(['key','label'])
    u=u[~u.key.duplicated(keep=False)].sample(frac=1,random_state=42).groupby('label').head(800)
    with threadpool_limits(limits=2):
        report['urgency']=fit('urgency',encode(u.user.tolist()),u.label.to_numpy(dtype=str))
    (ARTIFACTS/'research_metrics.json').write_text(json.dumps(report,indent=2))
