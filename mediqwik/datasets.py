"""Read-only dataset adapters and split isolation."""

import ast
import csv
import hashlib
import io
import json
import re
import sqlite3
import unicodedata
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FDA = "https://open.fda.gov/data/spl/"
DDINTER = "https://ddinter2.scbdd.com/download/"
SYMPTOM2DISEASE_SOURCE = "https://www.kaggle.com/datasets/niyarrbarman/symptom2disease"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def connect(path=DATA / "medication_safety.sqlite"):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def disease_name(name):
    normalized = normalize(name)
    return {"upper respiratory tract infection": "urti",
            "gastroesophageal reflux disease": "gerd",
            "diabetes mellitus type 2": "type 2 diabetes",
            "diabetes": "diabetes"}.get(normalized, normalized)


def symptom2disease():
    source = DATA / "symptom2disease/Symptom2Disease.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return [dict(text=row["text"].strip(), label=disease_name(row["label"]),
                     source="Symptom2Disease", group="", origin="unverified")
                for row in csv.DictReader(stream) if row["text"].strip() and row["label"].strip()]


DDX_SOURCE = "https://doi.org/10.6084/m9.figshare.22687585.v2"


def ddxplus_splits(per_class=(26, 12, 12)):
    folder = DATA / "ddxplus_english_v2"
    source_files = [DATA / "raw/ddxplus/release_train_patients.zip",
                    folder / "release_validate_patients.zip", folder / "release_test_patients.zip"]
    evidences = json.loads((folder / "release_evidences.json").read_text(encoding="utf8"))
    expected = len(json.loads((folder / "release_conditions.json").read_text(encoding="utf8")))
    seen_profiles = {}
    splits = []
    conflicts = 0
    for path, limit in zip(source_files, per_class, strict=True):
        counts, rows = Counter(), []
        with zipfile.ZipFile(path) as archive:
            with archive.open(archive.namelist()[0]) as content:
                for row in csv.DictReader(io.TextIOWrapper(content, encoding="utf8")):
                    label = disease_name(row["PATHOLOGY"])
                    if counts[label] >= limit:
                        continue
                    names = set()
                    for token in ast.literal_eval(row["EVIDENCES"]):
                        code = token.split("_@_", 1)[0]
                        evidence = evidences[code]
                        if "_@_" in token or evidence["data_type"] != "B" or evidence["is_antecedent"]:
                            continue
                        question = evidence["question_en"].strip().rstrip("?")
                        names.add(re.sub(r"^(?:do you (?:have|feel)|are you|have you)\s+", "",
                                         question, flags=re.I).strip())
                    profile = ", ".join(sorted(names))
                    if not profile:
                        continue
                    if profile in seen_profiles:
                        conflicts += label != seen_profiles[profile]
                        continue
                    seen_profiles[profile] = label
                    counts[label] += 1
                    rows.append(dict(label=label, text=profile, group="", origin="synthetic",
                                     source=DDX_SOURCE))
                    if len(counts) == expected and min(counts.values()) >= limit:
                        break
        splits.append(rows)
    previous = []
    for i, rows in enumerate(splits):
        kept, tokens = [], []
        for row in rows:
            names = set(row["text"].casefold().split(", "))
            if len(names) >= 3 and any(
                abs(len(names) - len(other)) <= 2 and len(names & other) / len(names | other) >= .85
                for other in previous
            ):
                continue
            kept.append(row)
            tokens.append(names)
        splits[i] = kept
        previous.extend(tokens)
    return *splits, conflicts


def profile_rows(limit_per_label=60):
    source = DATA / "raw/disease_symptom_2023/symptoms.csv"
    counts = Counter()
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        _, *columns = next(reader)
        for label, *values in reader:
            label = disease_name(label)
            if counts[label] >= limit_per_label:
                continue
            symptoms = [name for name, flag in zip(columns, values, strict=True) if flag == "1"]
            text = ", ".join(symptoms)
            if not symptoms or (label, text) in seen:
                continue
            seen.add((label, text))
            counts[label] += 1
            yield dict(text=text, label=label, source="Disease Symptoms and Patient Profile 2023",
                       group="", origin="unverified")


def medicine_labels():
    paths = sorted(DATA.glob("raw/otc_openfda/*.json")) + sorted(DATA.glob("openfda_label_sample/*.json"))
    latest = {}
    for path in paths:
        for record in json.loads(path.read_text(encoding="utf8"))["results"]:
            set_id = record.get("set_id")
            if set_id and (set_id not in latest or record.get("effective_time", "") >
                           latest[set_id].get("effective_time", "")):
                latest[set_id] = record
    with connect() as connection:
        for set_id, raw in connection.execute("SELECT id, record FROM spl"):
            record = json.loads(raw)
            latest.setdefault(record.get("set_id", set_id), record)
    result = {}
    for set_id, record in sorted(latest.items()):
        meta = record.get("openfda", {})
        category = meta.get("marketing_category", [])
        applications = meta.get("application_number", [])
        if (not any(re.fullmatch(r"(?:ANDA|NDA|BLA|M|part)\d+", value, re.I)
                    for value in applications) or
                any("unapproved" in value.casefold() or "homeopathic" in value.casefold()
                    for value in category)):
            continue
        indications = record.get("indications_and_usage", [])
        ingredients = sorted({normalize(value) for value in meta.get("substance_name", [])})
        product_type = meta.get("product_type", [])
        if not indications or not ingredients or not product_type:
            continue
        result[set_id] = dict(set_id=set_id, label=" + ".join(ingredients), ingredients=ingredients,
                              brands=meta.get("brand_name", []), generic_names=meta.get("generic_name", []),
                              category=category, application_numbers=applications,
                              prescription_status=product_type[0], indications=indications,
                              label_sections={key: record[key] for key in (
                                  "purpose", "warnings", "contraindications", "do_not_use", "ask_doctor",
                                  "ask_doctor_or_pharmacist", "drug_interactions", "pediatric_use",
                                  "pregnancy", "pregnancy_or_breast_feeding", "renal_impairment",
                                  "hepatic_impairment", "dosage_and_administration") if key in record},
                              jurisdiction="US", effective_date=record.get("effective_time"),
                              version=record.get("version"), source=FDA,
                              label_url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}")
    return result


def medicine_records(catalog):
    return [dict(text=" ".join(item["indications"]), label=item["label"], source=FDA,
                 group=item["set_id"], set_id=item["set_id"], origin="regulatory_label")
            for item in catalog.values()]


def split_records(records):
    """Group duplicates, near duplicates and declared patient/product families before sorting."""
    from difflib import SequenceMatcher

    parent = list(range(len(records)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def merge(a, b):
        parent[root(b)] = root(a)

    ids, texts, buckets = {}, {}, defaultdict(list)
    normalized = [re.sub(r"[^\w\s]", " ", normalize(row["text"])) for row in records]
    for index, (record, text) in enumerate(zip(records, normalized)):
        key = (record["source"], record["group"])
        if key[1]:
            merge(ids.setdefault(key, index), index)
        if text in texts:
            merge(texts[text], index)
            continue
        texts[text] = index
        token_set = set(text.split())
        # Shared nontrivial tokens generate comparison candidates across labels.
        keys = {word for word in token_set if len(word) >= 6}
        candidates = {other for key in keys for other in buckets[key]}
        for other in candidates:
            other_text = normalized[other]
            if min(len(text), len(other_text)) < .8 * max(len(text), len(other_text)):
                continue
            other_set = set(other_text.split())
            if (len(token_set & other_set) / max(1, len(token_set | other_set)) >= .84 or
                (len(token_set & other_set) / max(1, len(token_set | other_set)) >= .65 and
                 SequenceMatcher(None, text, other_text).ratio() >= .92)):
                merge(other, index)
        for key in keys:
            buckets[key].append(index)
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        grouped[root(index)].append((normalized[index], record))
    by_label = defaultdict(list)
    conflicts = 0
    for entries in grouped.values():
        labels = {row["label"] for _, row in entries}
        if len(labels) != 1:
            conflicts += 1
            continue
        distinct = list({text: row for text, row in entries}.values())
        fingerprint = hashlib.sha256(min(text for text, _ in entries).encode()).hexdigest()
        by_label[entries[0][1]["label"]].append((fingerprint, distinct))
    train, valid, test = [], [], []
    for groups in by_label.values():
        groups.sort()
        reserved = max(2, len(groups) // 5) if len(groups) >= 5 else 0
        for index, (_, rows) in enumerate(groups):
            split = valid if index < reserved else test if index < 2 * reserved else train
            split.extend(rows)
    return train, valid, test, conflicts
