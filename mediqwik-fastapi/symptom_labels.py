"""Public, non-personalized lookup of uses printed on source product labels."""
import json

from model import ROOT

ALIASES = {
    'head ache': 'headache',
    'mild headache': 'headache',
    'high temperature': 'fever',
    'back pain': 'backache',
    'muscle aches': 'body aches',
    'productive cough': 'cough with mucus',
    'cough with phlegm': 'cough with mucus',
    'dry nasal passages': 'dry nose',
    'common cold': 'cold',
}
COLD_GUIDANCE = [
    {'title': 'CDC: Manage Common Cold', 'url': 'https://www.cdc.gov/common-cold/treatment/'},
    {'title': 'MedlinePlus: Common Cold', 'url': 'https://medlineplus.gov/commoncold.html'},
]


class SymptomLabelDirectory:
    def __init__(self):
        path = ROOT / 'data' / 'symptom_label_directory.json'
        self.records = json.loads(path.read_bytes())
        self.supported_symptoms = sorted(
            {'cold'} | {symptom for row in self.records for symptom in row['indications']}
        )

    def lookup(self, symptoms):
        terms = dict.fromkeys(' '.join(term.casefold().split()) for term in symptoms)
        terms = dict.fromkeys(ALIASES.get(term, term) for term in terms)
        results = []
        for term in terms:
            labels = [
                {'ingredient': row['ingredient'], 'form': row['form'], 'market': row['market'],
                 'label_use': row['indications'][term], 'label_url': row['label_url'],
                 'label_effective_date': row['effective_time']}
                for row in self.records if term in row['indications']
            ]
            results.append({
                'symptom': term,
                'status': 'label_references' if labels else 'general_guidance' if term == 'cold' else 'no_label_match',
                'label_references': labels,
                'guidance_sources': COLD_GUIDANCE if term == 'cold' else [],
            })
        return {
            'reference_only': True,
            'message': 'Product label directory. Results describe labeled uses. Personal suitability requires a safety assessment.',
            'supported_symptoms': self.supported_symptoms,
            'results': results,
        }
