"""Deterministic cosine prototypes and held-out operating thresholds."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def unit(values):
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite embedding matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero embeddings are invalid")
    return matrix / norms


def spherical_centers(vectors, count):
    indices = [0]
    while len(indices) < count:
        residual = 1 - (vectors @ vectors[indices].T).max(axis=1)
        residual[indices] = -1
        index = int(residual.argmax())
        if residual[index] <= 1e-6:
            break
        indices.append(index)
    centers = vectors[indices]
    for _ in range(50):
        assignment = (vectors @ centers.T).argmax(axis=1)
        updated = []
        for i, center in enumerate(centers):
            total = vectors[assignment == i].sum(axis=0)
            norm = np.linalg.norm(total)
            updated.append(total / norm if norm > 1e-8 else center)
        updated = np.asarray(updated)
        if np.allclose(centers, updated, atol=1e-6):
            return updated
        centers = updated
    return centers


class MultiPrototypeMultiLabelCosineClassifier:
    def __init__(self, max_prototypes=5):
        self.max_prototypes = max_prototypes
        self.thresholds = {}
        self.metadata = {}

    def fit(self, embeddings, labels, examples=None):
        vectors = unit(embeddings)
        if len(labels) != len(vectors) or (examples is not None and len(examples) != len(vectors)):
            raise ValueError("Mismatched training records")
        label_sets = [{row} if isinstance(row, str) else set(row) for row in labels]
        self.classes = sorted(set().union(*label_sets))
        if not self.classes:
            raise ValueError("No training labels")
        self.references = []
        self.slices = {}
        matrices = []
        for label in self.classes:
            indices = [i for i, row in enumerate(label_sets) if label in row]
            subset = vectors[indices]
            count = min(self.max_prototypes, max(1, len(indices) // 5))
            centers = spherical_centers(subset, count)
            start = len(self.references)
            self.slices[label] = (start, start + len(centers))
            matrices.append(centers)
            for index in (centers @ subset.T).argmax(axis=1):
                self.references.append(examples[indices[index]] if examples is not None else {})
        self.prototypes = unit(np.concatenate(matrices))
        self.thresholds = {}
        return self

    def _similarity(self, embeddings):
        vectors = unit(embeddings)
        if vectors.shape[1] != self.prototypes.shape[1]:
            raise ValueError("Embedding dimension differs from the artifact")
        return np.clip(vectors @ self.prototypes.T, -1, 1)

    def get_matched_prototypes(self, embeddings):
        if len(embeddings) == 0:
            return []
        matrix = self._similarity(embeddings)
        matches = []
        for label, (start, end) in self.slices.items():
            region = matrix[:, start:end]
            row, col = np.unravel_index(region.argmax(), region.shape)
            matches.append(dict(label=label, similarity_score=float(region[row, col]),
                                group_index=int(row), prototype_id=start + int(col),
                                prototype=self.references[start + col]))
        return sorted(matches, key=lambda row: (-row["similarity_score"], row["label"]))

    def score(self, embeddings):
        if len(embeddings) == 0:
            return dict.fromkeys(self.classes, float("-inf"))
        return {row["label"]: row["similarity_score"] for row in self.get_matched_prototypes(embeddings)}

    def fit_thresholds(self, cases, labels):
        scores = [self.score(case) for case in cases]
        if len(scores) != len(labels):
            raise ValueError("Mismatched validation records")
        self.thresholds = {}
        for label in self.classes:
            ranked = sorted(((row[label], label in truth) for row, truth in zip(scores, labels)),
                            reverse=True)
            positives = sum(hit for _, hit in ranked)
            if positives < 2 or len(ranked) - positives < 2:
                continue
            best = (0.0, 0.0, 0.0)
            true_positives = 0
            for i, (threshold, hit) in enumerate(ranked, 1):
                true_positives += hit
                if i < len(ranked) and ranked[i][0] == threshold:
                    continue
                precision = true_positives / i
                if precision >= 0.6 and np.isfinite(threshold):
                    best = max(best, (2 * true_positives / (i + positives), precision, threshold))
            if best[0]:
                self.thresholds[label] = best[2]
        return self

    def predict(self, embeddings, top_k=None):
        rows = [row for row in self.get_matched_prototypes(embeddings)
                if row["similarity_score"] >= self.thresholds.get(row["label"], float("inf"))]
        return rows[:top_k]

    def predict_top_k(self, embeddings, top_k=5):
        return self.predict(embeddings, top_k)

    def get_supported_classes(self):
        return sorted(self.thresholds)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = dict(version=1, classes=self.classes, slices=self.slices, references=self.references,
                     thresholds=self.thresholds, metadata=self.metadata)
        stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                np.savez_compressed(stream, prototypes=self.prototypes, state=json.dumps(state))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        instance = cls()
        with np.load(path, allow_pickle=False) as artifact:
            instance.prototypes = np.asarray(artifact["prototypes"], dtype=np.float32)
            normalized = unit(instance.prototypes)
            if not np.allclose(instance.prototypes, normalized, atol=1e-5):
                raise ValueError("Artifact prototypes are not normalized")
            state = json.loads(artifact["state"].item())
        if state["version"] != 1 or len(state["references"]) != len(instance.prototypes):
            raise ValueError("Invalid model artifact")
        end = 0
        for label in state["classes"]:
            start, stop = state["slices"][label]
            if start != end or not start < stop <= len(instance.prototypes):
                raise ValueError("Invalid prototype offsets")
            end = stop
        if end != len(instance.prototypes) or set(state["slices"]) != set(state["classes"]):
            raise ValueError("Invalid prototype classes")
        if any(label not in state["classes"] or not -1 <= value <= 1
               for label, value in state["thresholds"].items()):
            raise ValueError("Invalid decision thresholds")
        for field in ("classes", "slices", "references", "thresholds", "metadata"):
            setattr(instance, field, state[field])
        return instance
