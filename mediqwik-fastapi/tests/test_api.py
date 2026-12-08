import unittest
import os
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from main import app


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        snapshot = Path(os.environ.get('MEDIQWIK_QDRANT_PATH', Path(__file__).resolve().parents[1] / 'qdrant'))
        copytree(snapshot, folder.name, dirs_exist_ok=True, ignore=ignore_patterns('.lock'))
        cls.enterClassContext(patch.dict(os.environ, {'MEDIQWIK_QDRANT_PATH': folder.name}))
        cls.client = cls.enterClassContext(TestClient(app))

    def test_local_index_and_reranking(self):
        search = app.state.disease
        self.assertEqual(search.client.count(search.collection).count, search.passage_count)
        labels = self.client.get('/conditions').json()['conditions']
        expanded = self.client.get('/conditions', params={'include_rare_phenotypes': True}).json()['conditions']
        self.assertEqual(len(expanded), len(search.labels))
        self.assertGreater(len(expanded), len(labels))
        self.assertIn('urti', labels)
        self.assertIn('diabetes', self.client.get('/conditions').json()['conditions'])
        result = self.client.post('/assess', json={'symptoms':'sneezing and runny nose'}).json()
        matches = result['disease_matches']
        self.assertIsNone(result['disease_match_message'])
        self.assertEqual(len({m['condition'].casefold() for m in matches}), 3)
        self.assertEqual([m['ranking_score'] for m in matches], sorted((m['ranking_score'] for m in matches), reverse=True))
        self.assertTrue(all(m['source'].startswith('https://') and m['matched_passage'] for m in matches))
        self.assertTrue(all(m['scope'] == 'general' for m in matches))
        self.assertEqual(result['disease_search_scope'], 'general')

    def test_disease_abstains_for_nonspecific_and_everyday_inputs(self):
        for route in ('/predict', '/assess'):
            for phrase in ('fever', 'feeling sleepy after lunch'):
                response = self.client.post(route, json={'symptoms': phrase})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result['disease_matches'], [])
                self.assertEqual(result['disease_match_message'],
                                 'No specific disease identified from the reported symptoms.')
                self.assertIn(result['disease_decision']['status'],
                              ('insufficient_specificity', 'possible_everyday_response'))

    def test_live_models_and_contract(self):
        for route in ('/predict', '/assess'):
            result = self.client.post(route, json={'symptoms': 'headache'}).json()
            self.assertEqual(result['reported_symptoms'], 'headache')
            self.assertIn('disease_matches', result)
            severity = result['severity_warning']
            self.assertEqual(severity['predicted_urgency'], 'Insufficient context')
            self.assertIsNone(severity['confidence'])
            self.assertEqual(self.client.post(route, json={'symptoms': ' '}).status_code, 422)

    def test_urgency_preserves_label_lookup(self):
        for label in ('Emergency', 'Urgent'):
            with patch.object(app.state.urgency, 'rank', return_value=[(label, .9)]):
                with patch.object(app.state.disease, 'assess', return_value=(
                    {'status': 'consider_condition_candidates', 'message': 'Test decision'}, [])):
                    result = self.client.post('/assess', json={
                        'symptoms': 'I have had a headache since early this morning'}).json()
            self.assertFalse(result['medicine_lookup_withheld'])
            self.assertTrue(result['medicine_reference_only'])
            self.assertEqual(result['severity_warning']['predicted_urgency'], label)
            self.assertTrue(result['medicines'])

    def test_label_lookup_uses_input_and_preserves_source(self):
        with patch.object(app.state.urgency, 'rank', return_value=[('Routine', .9)]):
            products = []
            for symptom in ('headache', 'occasional constipation'):
                result = self.client.post('/medicine-lookup', json={'symptoms':symptom, 'medical_history':['diabetes']}).json()
                first = result['medicines'][0]
                self.assertTrue(first['history_warning_matches'])
                self.assertIn(first['matched_passage'], ' '.join(first['indications_and_usage']))
                self.assertTrue(first['label_url'].startswith('https://dailymed.nlm.nih.gov/'))
                products.append(first['medicine'])
            self.assertNotEqual(*products)
