"""Normalize original source splits and bound duplicate leakage."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Iterator

from model import ROOT
from .download import CACHE, DDX_REV
from .schema import Case, Diagnosis, Observation

GRETEL = 'https://huggingface.co/datasets/gretelai/symptom_to_diagnosis'
DDXPLUS = 'https://mila-iqia.github.io/ddxplus/'


def signature(text: str) -> str:
    tokens = re.findall(r'\w+', text.casefold())
    return hashlib.sha256(' '.join(tokens).encode()).hexdigest()


def ddxplus(path: Path, split: str) -> Iterator[Case]:
    evidence = json.loads((ROOT / 'data/ddxplus-release_evidences.json').read_bytes())
    conditions = json.loads((ROOT / 'data/ddxplus-release_conditions.json').read_bytes())

    def diagnosis(name: str, weight: float | None = None) -> Diagnosis:
        code = conditions[name].get('icd10-id')
        return Diagnosis(name=name, code=code or None, code_system='ICD-10' if code else None,
                         source_weight=weight)

    with path.open(encoding='utf-8', newline='') as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            codes = ast.literal_eval(row['EVIDENCES'])
            # Group by source evidence, deliberately excluding demographic differences.
            group_id = signature('|'.join(sorted(codes)))
            observations = []
            for item in dict.fromkeys([row['INITIAL_EVIDENCE'], *codes]):
                key, separator, value = item.partition('_@_')
                meta = evidence[key]
                tag = 'observed' if separator and value else 'unknown'
                if meta['data_type'] == 'B':
                    tag = 'absent' if separator and value.casefold() in {'0', 'false'} else 'present'
                elif value in meta['value_meaning']:
                    value = meta['value_meaning'][value]['en']
                    if value in {'N', 'No'}:
                        tag = 'absent'
                    elif value == 'NA':
                        tag = 'unknown'
                observations.append(Observation(code=key, description=meta['question_en'],
                                                value=value or None, status=tag,
                                                is_history=meta['is_antecedent']))
            statements = []
            for obs in observations:
                if obs.status == 'unknown' or obs.is_history:
                    continue
                value = obs.value or ('Yes' if obs.status == 'present' else 'No')
                statements.append(f'{obs.description} {value}')
            yield Case(case_id=f'ddxplus:{split}:{index}', group_id=group_id,
                       source=DDXPLUS, revision=DDX_REV, split=split, synthetic=True,
                       diagnosis_verification='simulator_label', label_quality='expert-engineered simulation',
                       presentation=' '.join(statements) or 'No symptom evidence provided.',
                       observations=observations, age=int(row['AGE']), sex=row['SEX'],
                       diagnosis=diagnosis(row['PATHOLOGY']),
                       differential=[diagnosis(name, float(weight))
                                     for name, weight in ast.literal_eval(row['DIFFERENTIAL_DIAGNOSIS'])])


def gretel(path: Path, split: str) -> Iterator[Case]:
    for index, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines()):
        row = json.loads(line)
        text = row['input_text'].strip()
        yield Case(case_id=f'gretel:{split}:{index}', group_id=signature(text), source=GRETEL,
                   revision='722cfb0', split=split, synthetic=None, diagnosis_verification='dataset_label',
                   label_quality='Published dataset label, clinical verification unavailable',
                   original_description=text, presentation=text,
                   diagnosis=Diagnosis(name=row['output_text'].strip()))


def save_partitions(rows: list[Case], out: Path) -> dict:
    present = {}
    conflicts = set()
    label_count = Counter()
    source_splits = {}
    for case in rows:
        source_splits.setdefault(case.group_id, set()).add(case.split)
        previous = present.setdefault(case.group_id, case)
        if previous.diagnosis.name.casefold() != case.diagnosis.name.casefold():
            conflicts.add(case.group_id)
        elif case.split == 'train' and previous.split != 'train':
            present[case.group_id] = case
        label_count[case.source, case.split] += 1
    unique = [row for key, row in present.items() if key not in conflicts]
    unique = [
        row.model_copy(update={'split': 'validation'})
        if row.split == 'train' and int(signature(row.group_id)[:8], 16) % 10 == 0 else row
        for row in unique
    ]
    for split in ('train', 'validation', 'test'):
        with (out / f'cases-{split}.jsonl').open('w', encoding='utf-8') as stream:
            for row in unique:
                if row.split == split:
                    stream.write(row.model_dump_json() + '\n')
    return {'rows_before': len(rows), 'rows_after':len(unique),
            'source_split_counts_before':[{'source':source,'split':split,'count':n}
                                          for (source,split),n in label_count.items()],
            'conflicting_groups_removed':len(conflicts),
            'cross_split_duplicate_groups':sum(len(splits) > 1 for splits in source_splits.values()),
            'per_source_split_label': [{'source': source, 'split': split, 'label': label, 'rows': count}
                                       for (source, split, label), count in sorted(Counter(
                (r.source,r.split,r.diagnosis.name) for r in unique).items())]}


def run(out: Path) -> None:
    rows = []
    for split in ('train', 'test'):
        rows.extend(ddxplus(out / f'ddxplus-{split}.csv', split))
        rows.extend(gretel(ROOT.parent / f'gretel_{split}.jsonl', split))
    report = save_partitions(rows, out)
    (out / 'case_quality.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print({k:report[k] for k in ('rows_before','rows_after','conflicting_groups_removed')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=CACHE)
    args = parser.parse_args()
    run(args.out)
