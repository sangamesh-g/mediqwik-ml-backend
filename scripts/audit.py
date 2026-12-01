"""Inventory local source files without exposing patient records or private URLs."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

def main():
    report = {}
    root = Path("data")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_relative_to(root / "synthea"):
            continue
        with path.open("rb") as handle:
            entry = {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}
        if path.suffix == ".zip":
            with ZipFile(path) as archive:
                entry["members"] = {member.filename: member.file_size for member in archive.infolist()}
                for name in archive.namelist():
                    if name.endswith(".dta"):
                        with archive.open(name) as data:
                            frame = pd.read_stata(data, convert_categoricals=False)
                        entry.update(rows=len(frame), columns=len(frame.columns))
                        entry["triage"] = frame.rename(columns=str.lower)["immedr"].value_counts(dropna=False).to_dict()
                    if Path(name).name.startswith("release_") and "ddxplus" in str(path):
                        with archive.open(name) as data:
                            row_hashes = set()
                            label_counts = Counter()
                            missing = Counter()
                            rows = 0
                            for chunk in pd.read_csv(data, chunksize=50000):
                                rows += len(chunk)
                                row_hashes.update(pd.util.hash_pandas_object(chunk, index=False))
                                label_counts.update(chunk["PATHOLOGY"].value_counts().to_dict())
                                missing.update(chunk.isna().sum().to_dict())
                        entry.update(rows=rows, columns=chunk.columns.tolist(), missing=dict(missing),
                                     label_counts=dict(label_counts), exact_duplicate_rows=rows-len(row_hashes))
        elif path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                headers = next(reader)
                missing = Counter()
                rows = 0
                counts = Counter()
                seen = set()
                for row in reader:
                    rows += 1
                    missing.update(key for key, value in zip(headers, row) if not value.strip())
                    if path.parent.name == "symptom2disease":
                        counts[row[1]] += 1
                        seen.add(row[2])
                entry.update(rows=rows, columns=headers, missing=dict(missing))
                if counts:
                    entry.update(label_counts=dict(counts), duplicate_texts=rows-len(seen))
        elif path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            entry["entries"] = len(payload.get("results", payload))
        report[path.as_posix()] = entry
    report["data/synthea"] = {"files": sum(p.is_file() for p in (root / "synthea").rglob("*"))}
    Path("results").mkdir(exist_ok=True)
    Path("results/dataset_audit.json").write_text(json.dumps(report, indent=2, default=str))

if __name__ == "__main__":
    main()




