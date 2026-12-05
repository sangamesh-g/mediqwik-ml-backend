"""Train and benchmark separate disease and drug indication artifacts."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

from .algorithm import MultiPrototypeMultiLabelCosineClassifier
from .context import evidence_views, extract
from .datasets import (ROOT, ddxplus_splits, medicine_labels, medicine_records, normalize,
                       split_records, symptom2disease)
from .encoder import DEFAULT_MODEL, SentenceEncoder
from .schemas import Patient

MODEL_DIR = ROOT / "models"
REPORTS = ROOT / "reports"


def metrics(predictions, truth, classes, k=5):
    def ratio(n, d):
        return n / d if d else 0.0

    per_class = {}
    for label in classes:
        tp = sum(label in p and label in t for p, t in zip(predictions, truth))
        fp = sum(label in p and label not in t for p, t in zip(predictions, truth))
        fn = sum(label not in p and label in t for p, t in zip(predictions, truth))
        per_class[label] = dict(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                                f1=ratio(2 * tp, 2 * tp + fp + fn), support=tp + fn,
                                tp=tp, fp=fp, fn=fn)
    tp, fp, fn = (sum(row[key] for row in per_class.values()) for key in ("tp", "fp", "fn"))
    n = len(truth)
    counts = Counter(label for labels in truth for label in labels)
    rare = {label for label, count in counts.items() if count <= 5}
    multiple = [i for i, labels in enumerate(truth) if len(labels) > 1]
    return dict(cases=n, micro_precision=ratio(tp, tp + fp), micro_recall=ratio(tp, tp + fn),
                micro_f1=ratio(2 * tp, 2 * tp + fp + fn),
                **{f"macro_{key}": ratio(sum(v[key] for v in per_class.values()), len(classes))
                   for key in ("precision", "recall", "f1")},
                hamming_loss=ratio(fp + fn, n * len(classes)),
                exact_match=ratio(sum(set(p) == t for p, t in zip(predictions, truth)), n),
                recall_at_k=ratio(sum(ratio(len(set(p[:k]) & t), len(t)) for p, t in zip(predictions, truth)), n),
                precision_at_k=ratio(sum(len(set(p[:k]) & t) for p, t in zip(predictions, truth)), n * k),
                abstention_rate=ratio(sum(not p for p in predictions), n),
                coverage=ratio(sum(bool(p) for p in predictions), n),
                rare_label_recall=(ratio(sum(per_class[c]["tp"] for c in rare),
                                         sum(counts[c] for c in rare)) if rare else None),
                multi_condition_exact=(ratio(sum(set(predictions[i]) == truth[i] for i in multiple),
                                             len(multiple)) if multiple else None),
                per_class=per_class)


def representation(row, mode, task):
    if task == "medicine":
        return [row["text"]]
    patient = Patient(symptom_text=row["text"])
    symptoms, groups, _, _ = extract(patient)
    return [view[0] for view in evidence_views(row["text"], symptoms, groups, mode)]


def train(task, encoder, disease_source="symptom2disease", validation_only=False):
    catalog = medicine_labels() if task == "medicine" else None
    source = "openfda" if task == "medicine" else disease_source
    if source == "ddxplus":
        training, validation, test, conflicts = ddxplus_splits()
        records = training + validation + test
    else:
        records = medicine_records(catalog) if catalog is not None else symptom2disease()
        training, validation, test, conflicts = split_records(records)
    if not training:
        raise ValueError(f"No usable {task} training records")
    modes = ("whole", "groups", "combined") if task == "disease" else ("whole",)
    labels = [{row["label"]} for row in validation]
    y_train = [row["label"] for row in training]
    experiments = []
    selected = None
    contextual = None
    contextual_key = (-1, 0)
    best = (-1, 0)
    for mode in modes:
        representations = [representation(row, mode, task) for row in validation]
        flat = [text for case in representations for text in case]
        vectors = encoder.encode_training(flat) if flat else []
        offsets = [0]
        for case in representations:
            offsets.append(offsets[-1] + len(case))
        cases = [vectors[a:b] for a, b in zip(offsets, offsets[1:])]
        training_views = [representation(row, mode, task) for row in training]
        flattened = [(text, row) for views, row in zip(training_views, training) for text in views]
        embeddings = encoder.encode_training([text for text, _ in flattened])
        examples = [{"text": text, "source": row["source"], "origin": row["origin"],
                     **({"set_id": row["set_id"]} if "set_id" in row else {})}
                    for text, row in flattened]
        for count in (1, 3, 5, 10, 20):
            model = MultiPrototypeMultiLabelCosineClassifier(count)
            model.fit(embeddings, [row["label"] for _, row in flattened], examples)
            model.fit_thresholds(cases, labels)
            result = (metrics([[r["label"] for r in model.predict(case)] for case in cases],
                              labels, model.classes) if cases else None)
            experiments.append(dict(mode=mode, max_prototypes=count, validation=result))
            key = (result["micro_f1"] if result else 0, -count)
            if key > best:
                selected = (mode, count, model)
                best = key
            if mode == "groups" and key > contextual_key:
                contextual = (count, model)
                contextual_key = key
    mode, count, model = selected
    model.metadata = dict(task=task, source=source, mode=mode, encoder=encoder.identity, model_version="1.0.0",
                          max_prototypes=count, training_records=len(training),
                          validation_records=len(validation))
    REPORTS.mkdir(exist_ok=True)
    if validation_only:
        slug = hashlib.sha256(encoder.identity["name"].encode()).hexdigest()[:10]
        path = REPORTS / f"{task}_{source}_{slug}_validation.json"
        path.write_text(json.dumps(dict(model=model.metadata, best_micro_f1=max(0, best[0]),
                                        experiments=experiments), indent=2), encoding="utf8")
        print(path, "best validation micro F1", best[0], flush=True)
        return
    test_truth = [{row["label"]} for row in test]
    predictions, elapsed = [], []
    for row in test:
        start = perf_counter()
        views = representation(row, mode, task)
        vector = encoder.encode_training(views) if views else []
        predictions.append([entry["label"] for entry in model.predict(vector)])
        elapsed.append((perf_counter() - start) * 1000)
    artifact_name = "disease_ddxplus" if source == "ddxplus" else task
    path = Path(os.getenv("MEDIQWIK_MODEL_DIR", MODEL_DIR)) / f"{artifact_name}.npz"
    model.save(path)
    contextual_evaluation = None
    if contextual:
        contextual_count, contextual_model = contextual
        contextual_model.metadata = dict(model.metadata, task=f"{task}_contextual", mode="groups",
                                         max_prototypes=contextual_count)
        contextual_model.save(path.with_name(f"{artifact_name}_contextual.npz"))
        contextual_predictions = []
        for row in test:
            views = representation(row, "groups", task)
            case = encoder.encode_training(views) if views else []
            contextual_predictions.append([item["label"] for item in contextual_model.predict(case)])
        contextual_evaluation = dict(
            supported=contextual_model.get_supported_classes(), validation_micro_f1=contextual_key[0],
            test=metrics(contextual_predictions, test_truth, contextual_model.classes) if test else None)
    split_path = ROOT / "data/processed" / f"{artifact_name}_splits.json"
    split_path.parent.mkdir(exist_ok=True)
    split_path.write_text(json.dumps({
        name: [{"id": hashlib.sha256(normalize(row["text"]).encode()).hexdigest(),
                "label": row["label"], "origin": row["origin"], "source": row["source"],
                **({"text": row["text"]} if source == "ddxplus" else {})}
               for row in rows]
        for name, rows in zip(("train", "validation", "test"), (training, validation, test))
    }, indent=2), encoding="utf8")
    expected = (set(y_train) | {row["label"] for row in validation + test})
    if task == "disease":
        expected.update(json.loads(line)["disease"] for line in
                        (ROOT / "data/disease_class_audit.jsonl").read_text(encoding="utf8").splitlines())
    report = dict(model=model.metadata, input_records=len(records), conflicts_excluded=conflicts,
                  counts_by_split={"train": Counter(y_train),
                                   "validation": Counter(row["label"] for row in validation),
                                   "test": Counter(row["label"] for row in test)},
                  supported=model.get_supported_classes(),
                  unsupported=sorted(expected - set(model.get_supported_classes())),
                  fitted_classes=model.classes, prototype_bytes=model.prototypes.nbytes,
                  test_latency_ms_median=sorted(elapsed)[len(elapsed) // 2] if elapsed else None,
                  test=metrics(predictions, test_truth, model.classes) if test else None,
                  experiments=experiments, contextual_model=contextual_evaluation)
    (REPORTS / f"{artifact_name}_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if task == "medicine":
        (REPORTS / "medicine_indications.json").write_text(
            json.dumps(list(catalog.values()), indent=2), encoding="utf8")
    print(task, model.metadata, "supported", len(report["supported"]), "test",
          {k: v for k, v in (report["test"] or {}).items() if k != "per_class"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("disease", "medicine", "both"), default="both")
    parser.add_argument("--encoder", default=os.getenv("MEDIQWIK_ENCODER", DEFAULT_MODEL))
    parser.add_argument("--revision", default=os.getenv("MEDIQWIK_ENCODER_REVISION"))
    parser.add_argument("--device", default=os.getenv("MEDIQWIK_DEVICE", "cpu"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--disease-source", choices=("symptom2disease", "ddxplus"), default="symptom2disease")
    parser.add_argument("--validation-only", action="store_true",
                        help="Compare an encoder without using holdout scores or changing deployed artifacts")
    args = parser.parse_args()
    encoder = SentenceEncoder(args.encoder, args.revision, args.device, args.batch_size,
                              ROOT / ".training-cache")
    for task in ("disease", "medicine") if args.task == "both" else (args.task,):
        train(task, encoder, args.disease_source, args.validation_only)


if __name__ == "__main__":
    main()
