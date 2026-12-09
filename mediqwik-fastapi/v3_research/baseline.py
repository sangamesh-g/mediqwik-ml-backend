"""Reproduce original/v2 scores without changing or calling production endpoints."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import log2
import os
from pathlib import Path
import random
from shutil import copytree, ignore_patterns
from time import perf_counter

from sklearn.metrics import f1_score
from fastapi.testclient import TestClient

from main import app
from model import ROOT
from .download import CACHE
from .schema import Case

DEBUG_QUERY = 'Recurring high fever with chills, shivering, excessive sweating, headache, fatigue and nausea for 4 days.'


def normalize(name: str) -> str:
    return ' '.join(name.casefold().split())


def sample_test(path, per_class):
    groups = defaultdict(list)
    for line in path.read_text(encoding='utf-8').splitlines():
        case = Case.model_validate_json(line)
        groups[case.source, case.diagnosis.name].append(case)
    rng = random.Random(20261209)
    return [case for key in sorted(groups) for case in rng.sample(groups[key], min(per_class, len(groups[key])))]


def metrics(rows, key):
    ranks = [next((i for i, label in enumerate(row[key], 1) if label == row['answer']), None)
             for row in rows]
    covered = sum(bool(row[key]) for row in rows)
    n = len(rows)
    return {'n':n, 'coverage': covered/n, 'top1':sum(r == 1 for r in ranks)/n,
            'top3':sum(r is not None and r <= 3 for r in ranks)/n,
            'top5':sum(r is not None and r <= 5 for r in ranks)/n,
            'macro_f1':f1_score([row['answer'] for row in rows],
                                [row[key][0] if row[key] else '__abstain__' for row in rows],
                                average='macro', labels=sorted({row['answer'] for row in rows}), zero_division=0),
            'mrr':sum(1/r for r in ranks if r)/n,
            'ndcg5':sum(1/log2(r+1) for r in ranks if r and r<=5)/n}


def run(out, per_class):
    path = out / 'cases-test.jsonl'
    cases = sample_test(path, per_class)
    storage = out / 'baseline-qdrant'
    if not storage.exists():
        copytree(ROOT / 'qdrant', storage, ignore=ignore_patterns('.lock'))
    os.environ['MEDIQWIK_QDRANT_PATH'] = str(storage)
    rows = []
    with TestClient(app):
        state = app.state
        search = state.disease
        for case in cases:
            text = case.presentation
            start = perf_counter()
            old = state.legacy.model.rank(state.encoder.embed([text]))[0][:5]
            legacy_ms = (perf_counter()-start)*1000
            start = perf_counter()
            vector = search.encoder.embed([text])[0]
            decision = search.decision.classify(vector)
            trace = []
            matches = search.rank(text, vector, limit=5, trace=trace)
            labels = [normalize(item['condition']) for item in matches]
            rows.append({'case_id':case.case_id,'source':case.source,'answer':normalize(case.diagnosis.name),
                         'legacy':[normalize(label) for label,_ in old],
                         'v2_debug_top5':labels,
                         'v2_served':labels[:3] if decision['status']=='consider_condition_candidates' else [],
                         'candidate_hit': any(normalize(hit['condition'])==normalize(case.diagnosis.name) for hit in trace),
                         'v2_in_scope':normalize(case.diagnosis.name) in search.general_labels,
                         'v1_in_scope':normalize(case.diagnosis.name) in state.legacy.model.labels,
                         'v1_ms':legacy_ms,'v2_debug_ms':(perf_counter()-start)*1000})
            if len(rows)%20==0:
                print(f'Baseline evaluated {len(rows)}/{len(cases)}',flush=True)
        trace = []
        vector = search.encoder.embed([DEBUG_QUERY])[0]
        selected = search.rank(DEBUG_QUERY, vector, trace=trace)
        decision = search.decision.classify(vector)
        debug = {'decision':decision['status'],
                 'urgency':state.urgency.rank(state.encoder.embed([DEBUG_QUERY])[0])[0][0],
                 'ranked_before_abstention':[r['condition'] for r in selected],
                 'malaria_general_index': 'malaria' in search.general_labels,
                 'malaria_legacy_label': 'malaria' in state.legacy.model.labels,
                 'stages':trace}
    report = {'source_split_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'per_class_cap':per_class,'dataset_metrics':{},'febrile_debug':debug}
    for source in sorted({row['source'] for row in rows}):
        subset=[row for row in rows if row['source']==source]
        report['dataset_metrics'][source] = {
            'results': {name:metrics(subset,name) for name in ('legacy','v2_served','v2_debug_top5')},
            'candidate_recall_dense_sparse_union':sum(r['candidate_hit'] for r in subset)/len(subset),
            'general_exact_label_coverage':sum(r['v2_in_scope'] for r in subset)/len(subset),
            'legacy_exact_label_coverage':sum(r['v1_in_scope'] for r in subset)/len(subset),
            'mean_ms':{k:sum(r[k] for r in subset)/len(subset) for k in ('v1_ms','v2_debug_ms')}}
    (out/'baseline_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    (out/'baseline_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Baseline complete',len(rows),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=CACHE)
    parser.add_argument('--per-class',type=int,default=2)
    args = parser.parse_args()
    run(args.out,args.per_class)
