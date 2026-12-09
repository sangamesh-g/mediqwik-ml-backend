"""Regenerate the reviewed OTC label snapshot after checking both public sources."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import requests

from medicine import WARNING_SECTIONS

SET_ID = '0005aafa-08f8-4990-a54d-cc097195708f'
REVIEWED_DATE = '20260102'
INDICATIONS = {'headache': 'headache', 'backache': 'backache',
               'minor_muscle_aches': 'muscular aches',
               'menstrual_cramps': 'premenstrual and menstrual cramps'}


def gather():
    api = 'https://api.fda.gov/drug/label.json'
    response = requests.get(api, params={'search': f'set_id:"{SET_ID}"', 'limit': 1}, timeout=25)
    response.raise_for_status()
    row = response.json()['results'][0]
    spl_url = f'https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{SET_ID}.xml'
    xml = requests.get(spl_url, timeout=25)
    xml.raise_for_status()
    root = ET.fromstring(xml.content)
    set_id = root.find('{urn:hl7-org:v3}setId')
    revised = root.find('{urn:hl7-org:v3}effectiveTime')
    if (set_id is None or revised is None or set_id.get('root') != SET_ID
            or revised.get('value') != REVIEWED_DATE or row['effective_time'] != REVIEWED_DATE):
        raise ValueError('DailyMed and openFDA must match the reviewed label version')
    uses = row.get('indications_and_usage', [])
    if not all(excerpt in ' '.join(uses) for excerpt in INDICATIONS.values()):
        raise ValueError('The reviewed indications changed')
    record = {key: row[key] for key in ('set_id', 'effective_time', 'indications_and_usage', *WARNING_SECTIONS)
              if key in row}
    record.update(ingredient='acetaminophen', product='Pain Reliever Extra Strength (acetaminophen)',
                  reviewed_indications=INDICATIONS,
                  label_url=f'https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={SET_ID}',
                  dailymed_xml=spl_url)
    catalog = {'labels': [record], 'self_care_sources': [
        {'title': 'CDC guidance for managing common cold symptoms',
         'url': 'https://www.cdc.gov/common-cold/treatment/', 'scope': 'common cold'},
        {'title': 'MedlinePlus common cold information',
         'url': 'https://medlineplus.gov/commoncold.html', 'scope': 'common cold'},
    ]}
    path = Path(__file__).with_name('data') / 'medicine_label_references.json'
    path.write_text(json.dumps(catalog, indent=2) + '\n', encoding='utf-8')
    print('Verified openFDA and DailyMed label', SET_ID, REVIEWED_DATE)


if __name__ == '__main__':
    gather()
