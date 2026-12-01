"""Acquire authorized publisher files, leaving original inputs untouched."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import httpx

ROOT = Path("data/raw")
DDI_HEADER = ["DDInterID_A", "Drug_A", "DDInterID_B", "Drug_B", "Level"]
ZENODO = {
    "Diagnostic_Accuracy_Symptom_Checker_Apps_2020.xlsx": "628bcd3e02a8f04934295b4037b7cb8c",
    "Triage_Accuracy_Symptom_Checker_Apps_2020.xlsx": "6736e44bb7a72c6bbe8eb25b6b173dc4",
}

def verified_structure(path, name):
    if name.endswith(".csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            if next(reader) != DDI_HEADER or not all(len(row) == 5 and all(cell.strip() for cell in row) for row in reader):
                raise ValueError("Unexpected DDInter schema")
    else:
        with ZipFile(path) as archive:
            if name.endswith(".xlsx"):
                if "xl/workbook.xml" not in archive.namelist():
                    raise ValueError("Unexpected workbook contents")
            elif archive.namelist() not in (["release_train_patients.csv"], ["release_train_patients"]):
                raise ValueError("Unexpected training archive contents")
            if archive.testzip() is not None:
                raise ValueError("Invalid archive CRC")

def fetch(client, path, url, ceiling, md5=None, size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        candidate = Path(scratch) / path.name
        if path.exists():
            shutil.copyfile(path, candidate)
        else:
            with client.stream("GET", url) as response, candidate.open("wb") as output:
                response.raise_for_status()
                length = 0
                for chunk in response.iter_bytes():
                    length += len(chunk)
                    if length > ceiling:
                        raise ValueError("Download exceeds size ceiling")
                    output.write(chunk)
        with candidate.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if size is not None and size != candidate.stat().st_size:
            raise ValueError("Publisher size mismatch")
        if md5:
            with candidate.open("rb") as handle:
                if hashlib.file_digest(handle, "md5").hexdigest() != md5:
                    raise ValueError("Publisher checksum mismatch")
        verified_structure(candidate, path.name)
        actual = candidate.stat().st_size
        if not path.exists():
            os.replace(candidate, path)
        return {"file": path.as_posix(), "url": url, "bytes": actual, "sha256": sha, "publisher_md5": md5}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["ddinter", "zenodo", "ddxplus"])
    source = parser.parse_args().source
    with httpx.Client(timeout=35, follow_redirects=True) as client:
        if source == "zenodo":
            items = [(name, f"https://zenodo.org/records/6054093/files/{name}?download=1", 100_000, md5, None)
                     for name, md5 in ZENODO.items()]
            version, license_name = "6054093", "CC BY 4.0"
        elif source == "ddinter":
            items = []
            for code in "ADHLPV":
                name = f"ddinter_downloads_code_{code}.csv"
                items.append((name, f"https://ddinter2.scbdd.com/static/media/download/{name}", 10_000_000, None, None))
            version, license_name = "2.0", "CC BY-NC-SA 4.0"
        else:
            response = client.get("https://api.figshare.com/v2/articles/22687585/versions/2")
            response.raise_for_status()
            name = "release_train_patients.zip"
            file = next(item for item in response.json()["files"] if item["name"] == name)
            items = [(name, f"https://ndownloader.figshare.com/files/{int(file['id'])}", 250_000_000,
                      file["computed_md5"], file["size"])]
            version, license_name = "English v2", "CC BY 4.0"
        report = []
        errors = []
        for name, url, cap, md5, size in items:
            try:
                row = fetch(client, ROOT / source / name, url, cap, md5, size)
            except (httpx.HTTPError, ValueError, OSError) as error:
                errors.append((name, type(error).__name__))
                continue
            report.append({**row, "license": license_name, "version": version,
                           "verified_utc": datetime.now(timezone.utc).isoformat()})
    Path("results").mkdir(exist_ok=True)
    Path(f"results/acquisition_{source}.json").write_text(json.dumps({"files": report, "errors": errors}, indent=2))
    print(source, "verified", len(report), "failures", errors)
    if errors:
        raise SystemExit(1)

if __name__ == "__main__":
    main()


