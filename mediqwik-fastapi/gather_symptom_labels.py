"""Refresh the symptom label directory from openFDA and verify DailyMed versions."""
import json
from pathlib import Path
from xml.etree import ElementTree

import requests

PRODUCTS = [
    ('0005aafa-08f8-4990-a54d-cc097195708f', 'Acetaminophen (paracetamol)', 'oral tablet',
     {'fever':'temporarily reduces fever', 'headache':'headache', 'backache':'backache',
      'body aches':'muscular aches', 'toothache':'toothache',
      'menstrual cramps':'premenstrual and menstrual cramps'}),
    ('00c40e3b-6962-dfb4-e063-6294a90afec6', 'Guaifenesin', 'oral tablet',
     {'cough with mucus':'loosen phlegm (mucus)'}),
    ('2c7bac92-4596-40aa-a2f2-4ebe380f1f2f', 'Simethicone', 'oral capsule',
     {'gas and bloating':'pressure, bloating, and fullness'}),
    ('54f4086f-e443-4e7e-8c7e-94e152e1c256', 'Famotidine', 'oral tablet',
     {'heartburn':'relieves heartburn associated with acid indigestion and sour stomach'}),
    ('1771d3bf-954d-49ea-b260-3d356e5dcfa5', 'Polyethylene glycol 3350', 'oral powder',
     {'occasional constipation':'relieves occasional constipation'}),
    ('ed30a7f9-7132-42da-9bed-63a9b1c80ab2', 'Sodium chloride', 'nasal spray',
     {'dry nose':'dry, irritated nasal passages'}),
]
SECTIONS = ('warnings', 'do_not_use', 'ask_doctor', 'ask_doctor_or_pharmacist',
            'pregnancy_or_breast_feeding', 'drug_interactions', 'contraindications')


def gather():
    records = []
    with requests.Session() as session:
        for set_id, name, form, indications in PRODUCTS:
            response = session.get('https://api.fda.gov/drug/label.json',
                                   params={'search':f'set_id:"{set_id}"','limit':1}, timeout=25)
            response.raise_for_status()
            label = response.json()['results'][0]
            spl = session.get(f'https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{set_id}.xml', timeout=25)
            spl.raise_for_status()
            root = ElementTree.fromstring(spl.content)
            version = root.find('{urn:hl7-org:v3}effectiveTime')
            published_id = root.find('{urn:hl7-org:v3}setId')
            if published_id.get('root') != set_id or version.get('value') != label['effective_time']:
                raise ValueError(f'DailyMed and openFDA versions disagree for {set_id}')
            uses = ' '.join(' '.join(label.get('indications_and_usage', [])).split()).casefold()
            if any(excerpt.casefold() not in uses for excerpt in indications.values()):
                raise ValueError(f'Label uses changed for {set_id}: {uses}')
            records.append({'ingredient':name, 'form':form, 'market':'US', 'set_id':set_id,
                            'effective_time':label['effective_time'], 'indications':indications,
                            'label_url':f'https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}',
                            'warnings':{section: label[section] for section in SECTIONS if label.get(section)}})
    target = Path(__file__).with_name('data') / 'symptom_label_directory.json'
    target.write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    print(f'Verified {len(records)} product labels')


if __name__ == '__main__':
    gather()
