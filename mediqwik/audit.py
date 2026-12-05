"""Produce a reproducible workspace inventory without redistributing records."""

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from .datasets import DATA, DDINTER, FDA, ROOT, connect

SOURCE_OVERRIDES = {
    "raw/ddxplus": ("DDXPlus English", "https://doi.org/10.6084/m9.figshare.22687585.v2",
                   "CC BY 4.0", "English v2", "Synthetic single-condition reference pathology"),
    "raw/disease_symptom_2023": ("Disease and symptoms dataset 2023",
                               "https://doi.org/10.17632/2cxccsxydc.1",
                               "CC BY 4.0 for publisher release; local copy identity unverified",
                               "publisher V1", "Artificially generated single-label symptom profiles"),
    "raw/ddinter": ("DDInter", DDINTER, "CC BY-NC-SA 4.0", "2.0 snapshot",
                   "Known-positive interactions with incomplete coverage"),
    "raw/otc_openfda": ("openFDA OTC snapshots", FDA, "openFDA terms", "local snapshot",
                       "U.S. SPL label records. Product status and coverage require review"),
    "raw/dengue_brazil": ("Dengue source excerpts", None, "unverified", None,
                         "Local byte slices. Full dataset, integrity, and applicable terms require review"),
    "raw/zenodo": ("Symptom checker vignette studies", None, "unverified local copy", None,
                  "External diagnostic and triage benchmarking candidates"),
}


def tabular(reader, hashed=True):
    columns = next(reader, [])
    target = next((c for c in columns if c.casefold() in
                   {"diseases", "label", "pathology", "level", "interaction"}), None)
    target_index = columns.index(target) if target else None
    missing, labels = Counter(), Counter()
    seen = set()
    count = invalid = duplicates = 0
    for row in reader:
        count += 1
        if len(row) != len(columns):
            invalid += 1
            continue
        missing.update(column for column, value in zip(columns, row) if value is None or str(value).strip() == "")
        if target is not None:
            labels[str(row[target_index])] += 1
        if hashed:
            key = hashlib.blake2b(repr(tuple(row)).encode(), digest_size=16).digest()
            duplicates += key in seen
            seen.add(key)
    return dict(records=count, columns=columns, target=target,
                class_count=len(labels) if target else None, class_distribution=labels,
                missing_values=missing, duplicates=duplicates if hashed else None,
                malformed_rows=invalid)


def inspect(path):
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv", ".txt"}:
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as file:
            delimiter = "\t" if ext != ".csv" else ","
            return tabular(csv.reader(file, delimiter=delimiter))
    if ext in {".json", ".jsonl"}:
        if ext == ".json":
            payload = json.loads(path.read_text(encoding="utf8"))
            data = payload.get("results", list(payload.values())) if isinstance(payload, dict) else payload
        else:
            data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
        if not data or not all(isinstance(row, dict) for row in data):
            return {"records": len(data), "schema": "non-tabular JSON"}
        columns = sorted(set().union(*(row.keys() for row in data)))
        fields = tabular(iter([columns, *[[row.get(key) for key in columns] for row in data]]))
        return fields
    if ext == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            registration = {"archive_members": members}
            if len(members) == 1 and "patients" in path.name:
                with archive.open(members[0]) as content:
                    registration.update(tabular(csv.reader(io.TextIOWrapper(content, encoding="utf8"))))
            return registration
    if ext == ".sqlite":
        with connect(path) as database:
            tables = [row[0] for row in database.execute("SELECT name FROM sqlite_schema WHERE type='table'")]
            return {"tables": {name: {"records": database.execute(
                'SELECT count(*) FROM "' + name.replace('"', '""') + '"').fetchone()[0],
                "columns": [field[1] for field in database.execute("SELECT * FROM pragma_table_info(?)", (name,))]}
                for name in tables}}
    if ext in {".xlsx", ".xls", ".parquet"}:
        import pandas as pd

        if ext == ".parquet":
            frame = pd.read_parquet(path)
            return tabular(iter([list(frame.columns), *frame.fillna("").itertuples(index=False, name=None)]))
        sheets = pd.read_excel(path, sheet_name=None)
        return {"sheets": {name: tabular(iter([list(frame.columns), *frame.fillna("").itertuples(
            index=False, name=None)])) for name, frame in sheets.items()}}
    return {"inspection": "Reference or archive format inventoried without extracting rows"}


def main():
    paths = sorted(path for path in DATA.rglob("*") if path.is_file() and not path.name.startswith(".~lock")
                   and path.relative_to(DATA).parts[0] != "processed")
    manifest_path = DATA / "MEDIQWIK_dataset_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        by_hash = {row["sha256"].lower(): row for row in csv.DictReader(stream) if row["sha256"]}
    datasets = []
    for path in paths:
        relative = path.relative_to(DATA).as_posix()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = by_hash.get(digest, {})
        source = next((value for key, value in SOURCE_OVERRIDES.items() if relative.startswith(key + "/")),
                      (path.stem, None, "unverified", None, "Local research input or benchmark"))
        try:
            stats = inspect(path)
        except (ImportError, OSError, ValueError, csv.Error, zipfile.BadZipFile) as error:
            stats = {"inspection_error": f"{type(error).__name__}: {error}"}
        datasets.append(dict(path="data/" + relative, bytes=path.stat().st_size, sha256=digest,
                             dataset=manifest.get("dataset", source[0]),
                             source_url=manifest.get("source_page", source[1]),
                             version=manifest.get("version", source[3]),
                             download_date=manifest.get("date_downloaded_into_project"),
                             license=manifest.get("license", source[2]),
                             clinical_validation="not established for this pipeline",
                             known_limitations=manifest.get("scope", source[4]), **stats))
        print(relative, flush=True)
    output = ROOT / "reports/dataset_registry.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps({"datasets": datasets}, indent=2, default=str), encoding="utf8")


if __name__ == "__main__":
    main()
