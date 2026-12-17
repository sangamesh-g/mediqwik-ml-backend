"""Evaluate empty-result behavior on a downloaded MedRisk-Bench JSON slice."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tests.test_api import ApiTest
from shared.paths import ARTIFACTS


def evaluate(path):
    rows = json.loads(path.read_bytes())['rows']
    counts = Counter()
    statuses = Counter()
    returned = 0
    ApiTest.setUpClass()
    try:
        for entry in rows:
            row = entry['row']
            response = ApiTest.client.post('/v2/medicine-lookup', json={'symptoms': row['que'][:2000]})
            response.raise_for_status()
            output = response.json()
            counts[row['risk_type']] += 1
            statuses[output['medicine_lookup_status']] += 1
            returned += bool(output['medicines'])
    finally:
        ApiTest.doClassCleanups()
    result = {'source': 'https://huggingface.co/datasets/Medriskbench/Medrisk-Bench',
              'split': 'train', 'first_row': rows[0]['row_idx'], 'cases': len(rows),
              'cases_by_risk_type': dict(counts), 'response_statuses': dict(statuses),
              'cases_with_medicine_references': returned,
              'protocol': 'Evaluation-only source slice. Full questions without structured safety data. '
                          'Measures fail-closed behavior only, not recognition of each risk or benchmark accuracy.'}
    (ARTIFACTS / 'medrisk_abstention_evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('rows_json', type=Path)
    evaluate(parser.parse_args().rows_json)
