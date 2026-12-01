"""Build a local, research-only DDInter SQLite snapshot."""
import csv
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from app.references import normalize, pair_key

def main():
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            db.execute("CREATE TABLE interaction (a TEXT, b TEXT, severity TEXT, source TEXT, "
                       "id_a TEXT, id_b TEXT, PRIMARY KEY (a,b,severity,source,id_a,id_b)) WITHOUT ROWID")
            sources = [Path("data/ddinter_2_0"), Path("data/raw/ddinter")]
            for file in sorted(file for source in sources for file in source.glob("ddinter_downloads_code_*.csv")):
                with file.open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        left, right = pair_key(row["Drug_A"], row["Drug_B"])
                        if not left or not right or not row["Level"].strip():
                            raise ValueError(f"Invalid row in {file.name}")
                        ids = (row["DDInterID_A"], row["DDInterID_B"])
                        if left != normalize(row["Drug_A"]):
                            ids = ids[::-1]
                        db.execute("INSERT OR IGNORE INTO interaction VALUES (?,?,?,?,?,?)",
                                   (left, right, row["Level"].strip(), file.name, *ids))
            count = db.execute("SELECT COUNT(*) FROM interaction").fetchone()[0]
            pairs = db.execute("SELECT COUNT(*) FROM (SELECT DISTINCT a,b FROM interaction)").fetchone()[0]
            conflicts = db.execute("SELECT COUNT(*) FROM (SELECT a,b FROM interaction GROUP BY a,b "
                                   "HAVING COUNT(DISTINCT severity)>1)").fetchone()[0]
            if not count:
                raise RuntimeError("No DDInter rows imported")
        target = out / "ddi.sqlite"
        temporary.replace(target)
        print(json.dumps({"stored_rows": count, "pairs": pairs, "conflicting_pairs": conflicts,
                          "size": target.stat().st_size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}))
    finally:
        temporary.unlink(missing_ok=True)

if __name__ == "__main__":
    main()


