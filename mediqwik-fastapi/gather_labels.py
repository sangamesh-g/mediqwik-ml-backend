"""Build the bundled OTC reference catalog from public manufacturer label records."""
import json
from pathlib import Path
import requests
from medicine import WARNING_SECTIONS

ingredients = ['acetaminophen','ibuprofen','pseudoephedrine hydrochloride','guaifenesin',
               'loratadine','cetirizine hydrochloride','simethicone','calcium carbonate',
               'polyethylene glycol 3350','dextromethorphan hydrobromide','famotidine',
               'fexofenadine hydrochloride','psyllium husk','sodium chloride']
records=[]
for ingredient in ingredients:
    query=f'openfda.generic_name.exact:"{ingredient.upper()}" AND openfda.product_type.exact:"HUMAN OTC DRUG"'
    response=requests.get('https://api.fda.gov/drug/label.json',params={'search':query,'limit':10},timeout=30)
    if response.status_code==404:
        continue
    response.raise_for_status()
    for row in response.json()['results']:
        f=row['openfda']
        if not row.get('indications_and_usage') or not row.get('warnings') or not row.get('set_id'):
            continue
        if f.get('route')!=['ORAL'] or len(f.get('substance_name',[]))!=1:
            continue
        records.append({**{k:row[k] for k in ('indications_and_usage',*WARNING_SECTIONS,'set_id','effective_time') if k in row},
                        'product':f"{f['brand_name'][0]} ({ingredient})",
                        'label_url':'https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid='+row['set_id']})
        break
if len(records)<5:
    raise RuntimeError('Insufficient complete label records')
Path(__file__).with_name('data').joinpath('otc_labels.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
