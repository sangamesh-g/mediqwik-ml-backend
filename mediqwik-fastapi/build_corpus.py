"""Build the search corpus from symptom lists and MedlinePlus symptom sections."""
import argparse
from collections import Counter
from html import unescape
import json
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import pandas as pd

from model import ROOT

SOURCE = 'https://huggingface.co/datasets/sajjadhadi/disease-diagnosis-dataset/tree/d6112cea985c4219069791c7c20010d81e945698'


def plain(fragment):
    return ' '.join(unescape(re.sub('<[^>]+>', ' ', fragment)).split())


def build(archive):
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
                                source=SOURCE))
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
                                    source=topic.get('url')))
    medline_titles = {r['condition'].casefold() for r in records if r['source'] != SOURCE}
    records = [r for r in records if r['source'] != SOURCE or r['condition'].casefold() not in medline_titles]
    labels = sorted({r['condition'].casefold() for r in records})
    (ROOT / 'disease-labels.txt').write_text('\n'.join(labels) + '\n', encoding='utf-8')
    (ROOT / 'data/disease_passages.json').write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    print(len(records), len({r['condition'].casefold() for r in records}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('medlineplus_zip')
    build(parser.parse_args().medlineplus_zip)
