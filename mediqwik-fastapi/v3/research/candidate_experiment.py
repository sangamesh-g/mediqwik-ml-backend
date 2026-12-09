"""Offline train-only patient-case and prototype candidate ablations."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from qdrant_client import models
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from fastapi.testclient import TestClient

from v2.disease_search import lexical_vector
from main import app
from shared.model import normalize
from shared.paths import ARTIFACTS
from .baseline import DEBUG_QUERY, metrics, normalize as label_key, sample_test
from .download import CACHE
from .schema import Case


def batches(encoder, texts, batch_size=12):
    return np.vstack([encoder.embed(texts[i:i+batch_size]) for i in range(0,len(texts),batch_size)])


def train_sample(path: Path, held_out: set, per_class: int) -> list[Case]:
    groups = defaultdict(list)
    for line in path.read_text(encoding='utf-8').splitlines():
        row = Case.model_validate_json(line)
        if row.split != 'train' or row.group_id in held_out:
            raise ValueError('Training index received a held-out or invalid case')
        groups[row.source, label_key(row.diagnosis.name)].append(row)
    rng = random.Random(26)
    return [row for key in sorted(groups)
            for row in rng.sample(groups[key], min(len(groups[key]),per_class))]


def unique_labels(items, maximum=20):
    return list(dict.fromkeys(items))[:maximum]


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, name in enumerate(ranking, 1):
            scores[name] += 1/(10+rank)
    return sorted(scores, key=lambda name:(-scores[name],name))


def patient_ranking(search, collection, text, vector):
    dense = search.client.query_points(collection, query=vector.tolist(), using='biomed', limit=35).points
    sparse = search.client.query_points(collection, query=lexical_vector(text), using='terms', limit=35).points
    channels = [unique_labels(hit.payload['diagnosis'] for hit in hits) for hits in (dense, sparse)]
    return fuse(*channels), channels


def build_patient_index(search, train):
    chosen = [{'case_id':r.case_id,'group_id':r.group_id,'diagnosis':label_key(r.diagnosis.name),
               'diagnosis_code':r.diagnosis.code,'source':r.source,'synthetic':r.synthetic,
               'presentation':r.presentation} for r in train]
    identity = sha256(json.dumps(chosen, sort_keys=True).encode())
    with (ARTIFACTS/'biomed_encoder/model.onnx.gz').open('rb') as stream:
        identity.update(sha256(stream.read()).digest())
    name = 'research_patient_cases_' + identity.hexdigest()[:16]
    vectors = batches(search.encoder, [r.presentation for r in train])
    if not search.client.collection_exists(name):
        search.client.create_collection(name, vectors_config={
            'biomed':models.VectorParams(size=vectors.shape[1],distance=models.Distance.COSINE)},
            sparse_vectors_config={'terms':models.SparseVectorParams(modifier=models.Modifier.IDF)})
    if search.client.count(name).count != len(chosen):
        for start in range(0,len(chosen),128):
            batch=chosen[start:start+128]
            search.client.upsert(name,models.Batch(ids=list(range(start,start+len(batch))),
                vectors={'biomed':vectors[start:start+len(batch)].tolist(),
                         'terms':[lexical_vector(r['presentation']) for r in batch]},payloads=batch),wait=True)
    return name, vectors


def prototypes(train, vectors):
    by_label=defaultdict(list)
    for row, vector in zip(train,vectors,strict=True):
        by_label[label_key(row.diagnosis.name)].append(vector)
    labels = sorted(by_label)
    with threadpool_limits(limits=2):
        centers = [
            normalize(KMeans(n_clusters=min(len(by_label[label]),3),random_state=26,n_init=5)
                      .fit(np.stack(by_label[label])).cluster_centers_)
            for label in labels]
    return labels, np.vstack(centers), np.r_[0,np.cumsum([len(v) for v in centers])[:-1]]


def run(out: Path, per_class: int) -> None:
    baseline_path = out/'baseline_report.json'
    if not baseline_path.is_file():
        raise SystemExit('Run the V1/V2 baseline before the V3 ablation.')
    baseline = json.loads(baseline_path.read_bytes())
    test_path = out/'cases-test.jsonl'
    if baseline['source_split_sha256'] != sha256(test_path.read_bytes()).hexdigest():
        raise ValueError('The held-out data has changed since the baseline')
    observed = {r['case_id']:r for r in map(json.loads,(out/'baseline_rows.jsonl').read_text().splitlines())}
    test = sample_test(test_path, baseline['per_class_cap'])
    held_out = {Case.model_validate_json(line).group_id for line in test_path.read_text(encoding='utf-8').splitlines()}
    val_path = out/'cases-validation.jsonl'
    held_out.update(Case.model_validate_json(line).group_id for line in val_path.read_text(encoding='utf-8').splitlines())
    train = train_sample(out/'cases-train.jsonl',held_out,per_class)
    os.environ['MEDIQWIK_QDRANT_PATH'] = str(out/'baseline-qdrant')
    with TestClient(app):
        search = app.state.disease
        collection, vectors = build_patient_index(search,train)
        labels, centers, offsets = prototypes(train,vectors)
        results = []
        vectors = batches(search.encoder,[row.presentation for row in test])
        for case, vector in zip(test,vectors,strict=True):
            start = perf_counter()
            case_labels, _ = patient_ranking(search,collection,case.presentation,vector)
            scores = np.maximum.reduceat(centers @ vector,offsets)
            proto = [labels[i] for i in np.argsort(-scores,kind='stable')[:20]]
            old = observed[case.case_id]
            combined = fuse(old['v2_debug_top5'],case_labels,proto)
            results.append({**old,'patient_case_only':case_labels,'prototype_only':proto,'combined':combined,
                            'combined_served':combined[:3] if old['v2_served'] else [],
                            'combined_latency_overhead_ms':(perf_counter()-start)*1000})
        debug, channels = patient_ranking(search, collection, DEBUG_QUERY, search.encoder.embed([DEBUG_QUERY])[0])

        def malaria_rank(items):
            return items.index('malaria')+1 if 'malaria' in items else None

        debug_result = {
            'patient_case_top5':debug[:5],
            'malaria_patient_dense_rank':malaria_rank(channels[0]),
            'malaria_patient_sparse_rank':malaria_rank(channels[1]),
            'malaria_patient_fused_rank':malaria_rank(debug),
        }
        (out/'febrile_patient_trace.json').write_text(json.dumps(debug_result,indent=2)+'\n',encoding='utf-8')
    report = {'indexed_case_count':len(train),'prototype_labels':len(labels),'collection':collection,
              'split_matches_baseline':True,'datasets':{}}
    for source in sorted({row['source'] for row in results}):
        subset=[row for row in results if row['source']==source]
        report['datasets'][source] = {
            'metrics':{key:metrics(subset,key) for key in ('legacy','v2_served','v2_debug_top5',
                        'patient_case_only','prototype_only','combined','combined_served')},
            'recall_at_10':{key:sum(r['answer'] in r[key][:10] for r in subset)/len(subset)
                            for key in ('patient_case_only','prototype_only','combined')},
            'mean_extra_ms':sum(r['combined_latency_overhead_ms'] for r in subset)/len(subset)}
    (out/'candidate_ablation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Evaluated candidate ablation:',len(test),'cases using',len(train),'train-only points')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=CACHE)
    parser.add_argument('--train-per-class',type=int,default=8)
    args=parser.parse_args()
    run(args.out,args.train_per_class)
