"""Index the supplied FDA label snapshot for offline review."""
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

SOURCE = Path("data/openfda_label_sample/openfda_otc_acetaminophen_labels.json")
FIELDS = ("indications_and_usage", "purpose", "warnings", "contraindications",
          "active_ingredient", "dosage_forms_and_strengths", "dosage_and_administration")

def main():
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    source_bytes = SOURCE.read_bytes()
    labels = json.loads(source_bytes)["results"]
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with closing(sqlite3.connect(tmp)) as db, db:
            db.execute("CREATE TABLE label (set_id TEXT NOT NULL, version TEXT NOT NULL, effective_date TEXT, "
                       "ingredients TEXT, sections TEXT, source_sha256 TEXT NOT NULL, "
                       "PRIMARY KEY (set_id,version)) WITHOUT ROWID")
            db.execute("CREATE TABLE candidate (presentation TEXT NOT NULL, ingredient TEXT NOT NULL, "
                       "source TEXT NOT NULL, contraindication TEXT NOT NULL, "
                       "reviewed INTEGER NOT NULL CHECK (reviewed IN (0,1)), "
                       "PRIMARY KEY (presentation,ingredient)) WITHOUT ROWID")
            digest = hashlib.sha256(source_bytes).hexdigest()
            for label in labels:
                sections = {key: label[key] for key in FIELDS if key in label}
                db.execute("INSERT INTO label VALUES (?,?,?,?,?,?)",
                           (label["set_id"], str(label["version"]), label.get("effective_time"),
                            json.dumps(label.get("openfda", {}).get("substance_name", [])),
                            json.dumps(sections), digest))
        path = out / "evidence.sqlite"
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    report = {"size": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "source_sha256": digest, "label_records": len(labels), "reviewed_candidates": 0}
    Path("results").mkdir(exist_ok=True)
    Path("results/label_index.json").write_text(json.dumps(report, indent=2))
    print(report)

if __name__ == "__main__":
    main()

