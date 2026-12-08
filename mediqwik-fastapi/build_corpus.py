"""Build the search corpus from symptom lists and MedlinePlus symptom sections."""
import argparse
import ast
import csv
from collections import Counter, defaultdict
from html import unescape
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import pandas as pd

from model import ROOT

SOURCE = 'https://huggingface.co/datasets/sajjadhadi/disease-diagnosis-dataset/tree/d6112cea985c4219069791c7c20010d81e945698'


def plain(fragment):
    return ' '.join(unescape(re.sub('<[^>]+>', ' ', fragment)).split())


DDX_SOURCE = 'https://mila-iqia.github.io/ddxplus/'
HPO_SOURCE = 'https://github.com/obophenotype/human-phenotype-ontology/releases/tag/v2026-09-01'


def ddxplus_records():
    directory = ROOT / 'data'
    evidence = json.loads((directory / 'ddxplus-release_evidences.json').read_bytes())
    conditions = json.loads((directory / 'ddxplus-release_conditions.json').read_bytes())
    by_condition = defaultdict(Counter)
    with (directory / 'ddxplus-train-sample.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            positives = {code for code in ast.literal_eval(row['EVIDENCES'])
                         if code in evidence and evidence[code]['data_type'] == 'B'
                         and not evidence[code]['is_antecedent']}
            condition = conditions[row['PATHOLOGY']]['condition_name']
            by_condition[condition].update(sorted(positives))
    for condition, counts in sorted(by_condition.items()):
        questions = [evidence[code]['question_en'].rstrip('?') for code, _ in counts.most_common(10)]
        if questions:
            yield dict(condition=condition, passage='; '.join(questions), source=DDX_SOURCE,
                       dataset='ddxplus', scope='general')


def hpo_records(ontology, annotations):
    names = {}
    for term in ontology.read_text(encoding='utf-8').split('[Term]'):
        identifier = re.search(r'^id: (HP:\d+)$', term, re.M)
        name = re.search(r'^name: (.+)$', term, re.M)
        if identifier and name and 'is_obsolete: true' not in term:
            names[identifier[1]] = name[1]
    by_disease = defaultdict(dict)
    with annotations.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader((line for line in stream if not line.startswith('#')), delimiter='\t'):
            if (row['database_id'].startswith('ORPHA:') and row['aspect'] == 'P'
                    and not row['qualifier'] and row['hpo_id'] in names):
                by_disease[row['database_id'], row['disease_name']][row['hpo_id']] = row['frequency']
    order = {'HP:0040280': 0, 'HP:0040281': 1, 'HP:0040282': 2, '': 3,
             'HP:0040283': 4, 'HP:0040284': 5}
    for (identifier, disease), phenotypes in sorted(by_disease.items()):
        ranked = sorted(phenotypes, key=lambda key: (order.get(phenotypes[key], 3), key))
        terms = list(dict.fromkeys(names[key] for key in ranked if phenotypes[key] != 'HP:0040285'))
        if terms:
            yield dict(condition=disease, passage=', '.join(terms[:16]), source=HPO_SOURCE,
                       dataset='hpo_orphanet', scope='rare_phenotype', source_id=identifier)


def build(archive, ontology, annotations):
    records = []
    frame = pd.read_parquet(ROOT / 'data/diagnosis.parquet')
    for label, group in frame.groupby('diagnosis'):
        features = Counter()
        for case in group.text.unique():
            match = re.match(r'Patient reported these symptoms:\s*(.*?)\.\s*based on these symptoms', case, re.I)
            if match:
                phrases = re.split(r'\s+,| and (?=[^,]*$)', match[1].removesuffix(' may indicate'))
                features.update(sorted({p.strip().lower() for p in phrases if p.strip()}))
        if features:
            records.append(dict(condition=label, passage=', '.join(p for p, _ in features.most_common(10)),
                                source=SOURCE, dataset='sajjadhadi', scope='general'))
    with ZipFile(archive) as bundle:
        topics = ET.fromstring(bundle.read(bundle.namelist()[0]))
    for topic in topics.findall('health-topic'):
        if topic.get('language') != 'English':
            continue
        sections = re.split(r'<h[23][^>]*>(.*?)</h[23]>', topic.findtext('full-summary') or '',
                            flags=re.I | re.S)
        for heading, body in zip(sections[1::2], sections[2::2]):
            if re.search(r'\bsymptoms\b', plain(heading), re.I) and plain(body):
                bullets = re.search(r'<ul[^>]*>(.*?)</ul>', body, re.I | re.S)
                items = re.findall(r'<li[^>]*>(.*?)</li>', bullets[1], re.I | re.S) if bullets else []
                description = ', '.join(plain(item) for item in items) if items else plain(body)
                records.append(dict(condition=topic.get('title'), passage=' '.join(description.split()[:145]),
                                    source=topic.get('url'), dataset='medlineplus', scope='general'))
    medline_titles = {r['condition'].casefold() for r in records if r['source'] != SOURCE}
    records = [r for r in records if r['source'] != SOURCE or r['condition'].casefold() not in medline_titles]
    records.extend(ddxplus_records())
    records.extend(hpo_records(ontology, annotations))
    print(Counter(r['dataset'] for r in records))
    labels = sorted({r['condition'].casefold() for r in records})
    (ROOT / 'disease-labels.txt').write_text('\n'.join(labels) + '\n', encoding='utf-8')
    (ROOT / 'data/disease_passages.json').write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    print(len(records), len({r['condition'].casefold() for r in records}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('medlineplus_zip')
    parser.add_argument('hp_obo', type=Path)
    parser.add_argument('phenotype_hpoa', type=Path)
    args = parser.parse_args()
    build(args.medlineplus_zip, args.hp_obo, args.phenotype_hpoa)
