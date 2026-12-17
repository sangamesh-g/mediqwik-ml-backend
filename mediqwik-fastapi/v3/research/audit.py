"""Audit source coverage and duplication before attempting model changes."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import pandas as pd

from shared.paths import DATA
from v2.disease_search import CORPUS
from .baseline import normalize
from .cases import signature
from .download import CACHE
from .schema import Case

PRIORITY = ('malaria','dengue','typhoid','chikungunya','scrub typhus','leptospirosis',
            'diabetes','common cold','influenza','migraine','urinary tract infection')


def run(out: Path) -> dict:
    corpus = json.loads(CORPUS.read_bytes())
    passages = Counter(normalize(r['condition']) for r in corpus)
    scopes = defaultdict(set)
    for row in corpus:
        scopes[row['scope']].add(normalize(row['condition']))
    exact = Counter((normalize(r['condition']), signature(r['passage'])) for r in corpus)
    text_labels = defaultdict(set)
    for row in corpus:
        text_labels[signature(row['passage'])].add(normalize(row['condition']))

    diagnosis = pd.read_parquet(DATA / 'diagnosis.parquet', columns=['text','diagnosis'])
    suffix = diagnosis.text.str.extract(
        r'(?i)^Patient reported these symptoms:\s*(.*?)\.\s*based on these symptoms', expand=False)
    gretel = []
    cases_by_label = Counter()
    for split in ('train','validation','test'):
        for line in (out/f'cases-{split}.jsonl').read_text(encoding='utf-8').splitlines():
            case = Case.model_validate_json(line)
            cases_by_label[normalize(case.diagnosis.name)] += 1
            if case.case_id.startswith('gretel:'):
                gretel.append(case)
    gretel_signatures = {signature(row.presentation) for row in gretel}
    overlapping = {signature(text) for text in suffix.dropna().unique()} & gretel_signatures
    general_aliases = {**{name:{name} for name in PRIORITY}, 'influenza':{'influenza','flu'}}
    report = {
        'indexed_passages':len(corpus),'indexed_names':len(passages),
        'source_passages':dict(Counter(row['dataset'] for row in corpus)),
        'indexed_names_by_scope':{key:len(names) for key,names in scopes.items()},
        'exact_duplicate_passages_same_name':sum(count-1 for count in exact.values()),
        'same_text_multiple_names':sum(len(names)>1 for names in text_labels.values()),
        'sajjadhadi_rows':len(diagnosis),
        'sajjadhadi_counts_per_label':{label:int(count) for label,count in diagnosis.diagnosis.value_counts().items()},
        'sajjadhadi_prompt_rows_extracted':int(suffix.notna().sum()),
        'gretel_vs_sajjadhadi_exact_normalized_text_overlap':len(overlapping),
        'gretel_sajjadhadi_exact_label_overlap':len({normalize(c.diagnosis.name) for c in gretel}
                                                   & {normalize(name) for name in diagnosis.diagnosis.unique()}),
        'per_name_indexed_passages':dict(sorted(passages.items())),
        'priority_label_exact_coverage':[
            {'label':name,'general_index':bool(scopes['general'] & aliases),'all_index':bool(set(passages)&aliases),
             'patient_case_count':sum(cases_by_label[a] for a in aliases)}
            for name, aliases in general_aliases.items()],
        'caveat':'This is a normalized text overlap check only. Paraphrase leakage and unlinked synonyms remain possible.',
    }
    (out/'corpus_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print({k:report[k] for k in ('indexed_passages','indexed_names','indexed_names_by_scope',
                                  'gretel_vs_sajjadhadi_exact_normalized_text_overlap')})
    return report


if __name__ == '__main__':
    run(CACHE)
