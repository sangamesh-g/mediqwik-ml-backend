"""Download bounded, pinned research snapshots outside the deployed API."""
import argparse
import csv
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import requests

DDX_REPO = 'aai530-group6/ddxplus'
DDX_REV = '2ad986acc1ec62fb4a94171acc43f4fdd5bfde53'
DDX_FILES = f'https://huggingface.co/datasets/{DDX_REPO}/resolve/{DDX_REV}'
CACHE = Path(__file__).resolve().parents[2] / '.biomed-research' / 'v3'
DDX_FIELDS = ('AGE', 'SEX', 'PATHOLOGY', 'EVIDENCES', 'INITIAL_EVIDENCE', 'DIFFERENTIAL_DIAGNOSIS')


def download(out: Path, train_rows: int, test_rows: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with requests.Session() as session:
        for split, count in [('train', train_rows), ('test', test_rows)]:
            url = f'{DDX_FILES}/{split}.csv'
            destination = out / f'ddxplus-{split}.csv'
            pending = destination.with_suffix('.tmp')
            with session.get(url, stream=True, timeout=(20, 45)) as response:
                response.raise_for_status()
                response.encoding = 'utf-8'
                source = csv.DictReader(response.iter_lines(decode_unicode=True))
                if not set(DDX_FIELDS).issubset(source.fieldnames or []):
                    raise ValueError('DDXPlus source columns changed')
                with pending.open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, DDX_FIELDS, extrasaction='ignore')
                    writer.writeheader()
                    observed = 0
                    for row in islice(source, count):
                        writer.writerow(row)
                        observed += 1
                    if observed != count:
                        raise ValueError('Requested sample exceeded the released split')
            pending.replace(destination)
            with destination.open('rb') as stream:
                digest = sha256(stream.read()).hexdigest()
            manifest[destination.name] = {'source':url, 'row_count':count, 'sha256':digest}
            print(f'Saved {destination.name}: {count} rows', flush=True)
    (out / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=CACHE)
    parser.add_argument('--train-rows', type=int, default=24000)
    parser.add_argument('--test-rows', type=int, default=2000)
    args = parser.parse_args()
    download(args.out, args.train_rows, args.test_rows)
