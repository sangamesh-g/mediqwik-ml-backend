"""Serve the evaluated V3 patient-case candidate generator."""
from collections import defaultdict

import numpy as np
from qdrant_client import models

from shared.paths import ARTIFACTS
from v2.disease_search import lexical_vector


class PatientCaseSearch:
    def __init__(self, search):
        self.search = search
        self.client = search.client
        with np.load(ARTIFACTS / 'v3_patient_cases.npz', allow_pickle=False) as artifact:
            self.collection = str(artifact['collection'].item())
            vectors = artifact['vectors']
            labels = artifact['labels']
            sources = artifact['sources']
            offsets = artifact['sparse_offsets']
            indices = artifact['sparse_indices']
        self.labels = sorted(set(labels.tolist()))
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config={
                'biomed': models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)},
                sparse_vectors_config={'terms': models.SparseVectorParams(modifier=models.Modifier.IDF)})
        if self.client.count(self.collection).count != len(labels):
            for start in range(0, len(labels), 128):
                stop = min(start + 128, len(labels))
                terms = []
                for row in range(start, stop):
                    term_ids = indices[offsets[row]:offsets[row+1]].tolist()
                    terms.append(models.SparseVector(indices=term_ids, values=[1.0]*len(term_ids)))
                self.client.upsert(self.collection, models.Batch(
                    ids=list(range(start, stop)), vectors={'biomed':vectors[start:stop].tolist(), 'terms':terms},
                    payloads=[{'diagnosis':str(labels[row]), 'source':str(sources[row])}
                              for row in range(start, stop)]), wait=True)

    def assess(self, symptoms):
        vector = self.search.encoder.embed([symptoms])[0]
        decision = self.search.decision.classify(vector)
        if decision['status'] != 'consider_condition_candidates':
            return decision, []
        dense = self.client.query_points(self.collection, query=vector.tolist(), using='biomed', limit=35).points
        sparse = self.client.query_points(self.collection, query=lexical_vector(symptoms), using='terms', limit=35).points
        scores = defaultdict(float)
        sources = defaultdict(set)
        for hits in (dense, sparse):
            channel = {}
            for hit in hits:
                label = hit.payload['diagnosis']
                channel.setdefault(label, None)
                sources[label].add(hit.payload['source'])
            for rank, label in enumerate(list(channel)[:20], 1):
                scores[label] += 1 / (10 + rank)
        ranking = sorted(scores, key=lambda label: (-scores[label], label))[:3]
        return decision, [{'condition':label, 'ranking_score':scores[label],
                           'sources':sorted(sources[label])} for label in ranking]
