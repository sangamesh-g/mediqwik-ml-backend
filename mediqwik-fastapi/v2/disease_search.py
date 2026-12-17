"""Local biomedical disease retrieval. Only reference passages enter Qdrant."""
import re
import zlib
import hashlib
import json
import os
import numpy as np
from qdrant_client import QdrantClient, models
from shared.model import SentenceEncoder
from shared.paths import ARTIFACTS, DATA, QDRANT
from .evidence_decision import EvidenceDecision

CORPUS = DATA / 'disease_passages.json'
VECTORS = ARTIFACTS / 'disease_vectors.npz'


def document(row):
    return row['condition'] + '. ' + row['passage']


def lexical_vector(text):
    stop_words = {'and', 'after', 'all', 'are', 'can', 'day', 'does', 'during',
                  'excessive', 'feel', 'feeling', 'for', 'frequent', 'from', 'had',
                  'has', 'have', 'into', 'mild', 'more', 'often', 'only', 'out',
                  'some', 'that', 'the', 'this', 'very', 'was', 'were', 'with', 'without'}
    words = re.findall(r'[a-z]{3,}', text.casefold())
    indices = sorted({zlib.crc32(word[:5].encode()) for word in words if word not in stop_words})
    return models.SparseVector(indices=indices, values=[1.0] * len(indices))


def build_vectors():
    rows = json.loads(CORPUS.read_bytes())
    encoder = SentenceEncoder(ARTIFACTS / 'biomed_encoder')
    vectors = np.vstack([encoder.embed([document(row) for row in rows[i:i+8]])
                         for i in range(0, len(rows), 8)])
    np.savez_compressed(VECTORS, vectors=vectors, corpus_sha=hashlib.sha256(CORPUS.read_bytes()).hexdigest())


class DiseaseSearch:
    def __init__(self):
        self.encoder = SentenceEncoder(ARTIFACTS / 'biomed_encoder')
        self.reranker = SentenceEncoder(ARTIFACTS / 'biomed_reranker')
        self.open_index()
        try:
            self.decision = EvidenceDecision(self.client, index_examples=not os.getenv('VERCEL'))
        except Exception:
            self.client.close()
            raise

    def open_index(self):
        rows = json.loads(CORPUS.read_bytes())
        self.labels = sorted({row['condition'].casefold() for row in rows})
        self.general_labels = sorted({
            row['condition'].casefold() for row in rows if row['scope'] == 'general'
        })
        self.passage_count = len(rows)
        with np.load(VECTORS, allow_pickle=False) as stored:
            vectors = stored['vectors']
            if stored['corpus_sha'].item() != hashlib.sha256(CORPUS.read_bytes()).hexdigest():
                raise ValueError('Disease corpus changed. Run python -m v2.disease_search to rebuild vectors.')
        self.collection = 'hybrid_v3_' + hashlib.sha256(VECTORS.read_bytes()).hexdigest()[:16]
        default_location = ':memory:' if os.getenv('VERCEL') else str(QDRANT)
        location = os.getenv('MEDIQWIK_QDRANT_PATH', default_location)
        self.client = QdrantClient(':memory:') if location == ':memory:' else QdrantClient(path=location)
        try:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(self.collection, vectors_config={'biomed': models.VectorParams(
                    size=768, distance=models.Distance.COSINE)}, sparse_vectors_config={
                        'terms': models.SparseVectorParams(modifier=models.Modifier.IDF)})
            if self.client.count(self.collection).count != len(rows):
                for i in range(0, len(rows), 128):
                    batch = models.Batch(ids=list(range(i, min(i+128, len(rows)))),
                                         vectors={'biomed': vectors[i:i+128].tolist(),
                                                  'terms': [lexical_vector(document(r)) for r in rows[i:i+128]]},
                                         payloads=rows[i:i+128])
                    self.client.upsert(self.collection, batch, wait=True)
        except Exception:
            self.client.close()
            raise

    def assess(self, symptoms, include_rare_phenotypes=False):
        vector = self.encoder.embed([symptoms])[0]
        decision = self.decision.classify(vector)
        matches = []
        if decision['status'] == 'consider_condition_candidates':
            matches = self.rank(symptoms, vector, include_rare_phenotypes)
        return decision, matches

    def rank(self, symptoms, vector, include_rare_phenotypes=False, *, limit=3, trace=None):
        scope = None if include_rare_phenotypes else models.Filter(must=[
            models.FieldCondition(key='scope', match=models.MatchValue(value='general'))
        ])
        dense = self.client.query_points(self.collection, query=vector.tolist(), using='biomed',
                                         limit=20, query_filter=scope, with_vectors=['biomed']).points
        sparse = self.client.query_points(self.collection, query=lexical_vector(symptoms), using='terms',
                                          limit=16, query_filter=scope, with_vectors=['biomed']).points
        hits = list({hit.id: hit for hit in dense + sparse}.values())
        if not hits:
            return []
        pairs = [(symptoms, document(hit.payload)) for hit in hits]
        logits = np.concatenate([self.reranker.infer(pairs[i:i+4], 'logits')[0].reshape(-1)
                                 for i in range(0, len(pairs), 4)])
        # Reciprocal rank fusion retains strong symptom overlap when reranker
        # logits are close. The cross-encoder and lexical match each receive twice the dense weight.
        ordering = np.argsort(-logits, kind='stable')
        fused = {hit.id: 2 / (10 + position) for position, hit in enumerate(
            (hits[i] for i in ordering), start=1)}
        for retrieved, weight in ((dense, 1), (sparse, 2)):
            for position, hit in enumerate(retrieved, start=1):
                fused[hit.id] += weight / (10 + position)
        fused_order = sorted(ordering, key=lambda index: fused[hits[index].id], reverse=True)
        if trace is not None:
            dense_ranks = {hit.id: rank for rank, hit in enumerate(dense, 1)}
            sparse_ranks = {hit.id: rank for rank, hit in enumerate(sparse, 1)}
            cross_ranks = {hits[i].id: rank for rank, i in enumerate(ordering, 1)}
            selected = set()
            for position, i in enumerate(fused_order, 1):
                hit = hits[i]
                key = hit.payload['condition'].casefold()
                reason = 'duplicate_condition' if key in selected else 'below_output_limit' if len(selected) >= limit else None
                selected.add(key)
                trace.append({'condition': hit.payload['condition'], 'dataset': hit.payload['dataset'],
                              'dense_rank': dense_ranks.get(hit.id), 'sparse_rank': sparse_ranks.get(hit.id),
                              'cross_encoder_rank': cross_ranks[hit.id], 'fused_rank': position,
                              'cross_encoder_score': float(logits[i]), 'ranking_score': fused[hit.id],
                              'exclusion_reason': reason})
        results = []
        seen = set()
        for i in fused_order:
            hit = hits[i]
            name = hit.payload['condition'].casefold()
            if name in seen:
                continue
            seen.add(name)
            results.append({'condition':hit.payload['condition'], 'score':float(logits[i]), 'ranking_score':fused[hit.id],
                            'cosine_similarity':float(np.dot(vector, hit.vector['biomed'])), 'matched_passage':hit.payload['passage'],
                            'source':hit.payload['source'], 'dataset':hit.payload['dataset'],
                            'scope':hit.payload['scope'], 'source_id':hit.payload.get('source_id')})
            if len(results) == limit:
                break
        return results


if __name__ == '__main__':
    build_vectors()
