"""Acquire public DDXPlus English v2 records and US openFDA indication labels."""

import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
INGREDIENTS = ("acetaminophen", "ibuprofen", "loratadine", "cetirizine", "fexofenadine",
               "diphenhydramine", "guaifenesin", "dextromethorphan", "menthol",
               "calcium carbonate", "omeprazole", "famotidine", "naproxen", "hydrocortisone",
               "clotrimazole", "loperamide")


def collect(job):
    path, url, checksum, license_name = job
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as response, temp.open("wb") as output:
                shutil.copyfileobj(response, output)
            if checksum:
                with temp.open("rb") as stream:
                    if hashlib.file_digest(stream, "md5").hexdigest() != checksum:
                        raise ValueError("Publisher checksum mismatch")
            elif not json.loads(temp.read_bytes()).get("results"):
                raise ValueError("Empty label response")
            temp.replace(path)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(path.name, path.stat().st_size, flush=True)
    return dict(path=path.relative_to(ROOT).as_posix(), url=url, sha256=digest,
                license=license_name, download_date=date.today().isoformat())


def main():
    with urlopen("https://api.figshare.com/v2/articles/22687585/versions/2", timeout=45) as response:
        files = json.load(response)["files"]
    jobs = []
    for item in files:
        name = Path(item["name"]).name
        folder = "raw/ddxplus" if name == "release_train_patients.zip" else "ddxplus_english_v2"
        jobs.append((ROOT / "data" / folder / name, item["downloadUrl"] if "downloadUrl" in item else item["download_url"], item["computed_md5"], "CC BY 4.0"))
    for ingredient in INGREDIENTS:
        query = f'openfda.generic_name:"{ingredient}" AND openfda.product_type:"HUMAN OTC DRUG" AND _exists_:indications_and_usage'
        url = "https://api.fda.gov/drug/label.json?" + urlencode(dict(search=query, limit=100))
        jobs.append((ROOT / "data/raw/otc_openfda" / (ingredient.replace(" ", "_") + ".json"),
                     url, None, "openFDA public domain/CC0, subject to source terms"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        registry = list(pool.map(collect, jobs))
    (ROOT / "reports/acquisition.json").write_text(json.dumps(registry, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

