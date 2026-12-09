"""Audit real published case reports locally. Promote only after manual review."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from .cases import signature
from .download import CACHE
from .schema import Case, Diagnosis

SOURCE = 'https://huggingface.co/datasets/zou-lab/MedCaseReasoning'
REVISION = '469a5365bc534b5b2b9cfbc52b2ef2a10f43a339'
POST_DIAGNOSIS = re.compile(
    r'\b(final diagnosis|confirmed the diagnosis|diagnosis was established|was treated with|'
    r'was diagnosed with|biopsy confirmed|pathology confirmed|treatment was initiated)\b', re.I
)


def audit(path: Path, out: Path) -> dict:
    frame = pd.read_parquet(path, columns=['case_prompt','final_diagnosis','pmcid'])
    omitted = {'missing_fields':0, 'literal_label_or_late_care_marker':0, 'duplicate':0}
    seen = set()
    accepted = 0
    with (out/'medcase-review-only.jsonl').open('w', encoding='utf-8') as stream:
        for row in frame.itertuples(index=False):
            if pd.isna(row.case_prompt) or pd.isna(row.final_diagnosis) or pd.isna(row.pmcid):
                omitted['missing_fields'] += 1
                continue
            text, label = row.case_prompt.strip(), row.final_diagnosis.strip()
            if not text or not label:
                omitted['missing_fields'] += 1
                continue
            if re.search(r'(?<!\w)'+re.escape(label)+r'(?!\w)',text,re.I) or POST_DIAGNOSIS.search(text):
                omitted['literal_label_or_late_care_marker'] += 1
                continue
            key = signature(text)
            if key in seen:
                omitted['duplicate'] += 1
                continue
            seen.add(key)
            case = Case(case_id=f'medcase:{row.pmcid}',group_id=row.pmcid,
                        source=SOURCE,revision=REVISION,split='test',synthetic=False,
                        diagnosis_verification='published_case_label',
                        label_quality='Review-only candidate. Check publication license and clinical leakage.',
                        original_description=text,presentation=text,diagnosis=Diagnosis(name=label))
            stream.write(case.model_dump_json()+'\n')
            accepted += 1
    report = {'source':SOURCE,'revision':REVISION,'sampled':len(frame),'review_queue':accepted,
              'omitted':omitted,'used_for_training':False,'used_for_benchmark':False,
              'limitations':'The lexical screen does not exclude aliases, post-workup clues or case report selection bias.'}
    (out/'medcase_quality.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=CACHE)
    args=parser.parse_args()
    print(json.dumps(audit(args.out/'medcase-test.parquet',args.out),indent=2))
