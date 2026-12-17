import unittest
import os
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from main import app
from shared.paths import QDRANT


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        snapshot = Path(os.environ.get('MEDIQWIK_QDRANT_PATH', QDRANT))
        copytree(snapshot, folder.name, dirs_exist_ok=True, ignore=ignore_patterns('.lock'))
        cls.enterClassContext(patch.dict(os.environ, {'MEDIQWIK_QDRANT_PATH': folder.name}))
        cls.client = cls.enterClassContext(TestClient(app))

    def test_v2_routes_and_documentation(self):
        schema = self.client.get('/v2/openapi.json').json()
        self.assertEqual(schema['info']['version'], '2.2.0')
        self.assertEqual(set(schema['paths']), {
            '/v2/health', '/v2/assess', '/v2/predict', '/v2/conditions',
            '/v2/medicine-lookup', '/v2/medicine-labels',
        })
        self.assertEqual(self.client.get('/v2/health').json(), {'status': 'ok'})
        self.assertEqual(self.client.get('/v2/docs').status_code, 200)
        self.assertEqual(self.client.get('/', follow_redirects=False).headers['location'], '/docs')
        self.assertEqual(self.client.get('/docs').status_code, 200)
        combined = self.client.get('/openapi.json').json()['paths']
        self.assertEqual(set(combined), set(schema['paths']) | {'/health', '/conditions', '/predict', '/assess',
            '/v3/health', '/v3/predict', '/v3/assess', '/v4/health', '/v4/predict', '/v4/assess'})

    def test_original_django_assessment_contract(self):
        symptoms = 'Burning when urinating, frequent urge and lower abdominal pressure.'
        self.assertEqual(self.client.get('/health').json(), {'status': 'ok'})
        self.assertEqual(len(self.client.get('/conditions').json()['conditions']), 22)
        prediction = self.client.post('/predict', json={'symptoms': symptoms, 'top_k': 2})
        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(len(prediction.json()['predictions']), 2)
        self.assertEqual(prediction.json()['predictions'][0]['condition'], 'urinary tract infection')
        assessment = self.client.post('/assess', json={
            'symptoms': symptoms, 'medical_history': ['diabetes'], 'medicine_limit': 1, 'top_k': 2,
        })
        self.assertEqual(assessment.status_code, 200)
        result = assessment.json()
        self.assertEqual(result['confidence_type'], 'uncalibrated_cosine_similarity')
        self.assertEqual(len(result['disease_matches']), 2)
        self.assertIn('confidence', result['disease_matches'][0])
        self.assertEqual(len(result['medicines']), 1)
        self.assertIn('warnings', result['medicines'][0])
        self.assertIn('severity_warning', result)

    def test_local_index_and_reranking(self):
        search = app.state.disease
        self.assertEqual(search.client.count(search.collection).count, search.passage_count)
        labels = self.client.get('/v2/conditions').json()['conditions']
        expanded = self.client.get('/v2/conditions', params={'include_rare_phenotypes': True}).json()['conditions']
        self.assertEqual(len(expanded), len(search.labels))
        self.assertGreater(len(expanded), len(labels))
        self.assertIn('urti', labels)
        self.assertIn('diabetes', self.client.get('/v2/conditions').json()['conditions'])
        result = self.client.post('/v2/assess', json={'symptoms':'sneezing and runny nose'}).json()
        matches = result['disease_matches']
        self.assertIsNone(result['disease_match_message'])
        self.assertEqual(len({m['condition'].casefold() for m in matches}), 3)
        self.assertEqual([m['ranking_score'] for m in matches], sorted((m['ranking_score'] for m in matches), reverse=True))
        self.assertTrue(all(m['source'].startswith('https://') and m['matched_passage'] for m in matches))
        self.assertTrue(all(m['scope'] == 'general' for m in matches))
        self.assertEqual(result['disease_search_scope'], 'general')

    def test_disease_abstains_for_nonspecific_and_everyday_inputs(self):
        for route in ('/v2/predict', '/v2/assess'):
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
        for route in ('/v2/predict', '/v2/assess'):
            result = self.client.post(route, json={'symptoms': 'headache'}).json()
            self.assertEqual(result['reported_symptoms'], 'headache')
            self.assertIn('disease_matches', result)
            severity = result['severity_warning']
            self.assertEqual(severity['predicted_urgency'], 'Insufficient context')
            self.assertIsNone(severity['confidence'])
            self.assertEqual(self.client.post(route, json={'symptoms': ' '}).status_code, 422)

    def test_urgent_medicine_gate_on_all_routes(self):
        payload = {
            'symptoms': 'I have mild headache pain and want temporary relief today.',
            'medication_context': self.context(),
        }
        for label in ('Emergency', 'Urgent'):
            with patch.object(app.state.urgency, 'rank', return_value=[(label, .9)]):
                for route in ('/v2/assess', '/v2/predict', '/v2/medicine-lookup'):
                    response = self.client.post(route, json=payload)
                    self.assertEqual(response.status_code, 200)
                    result = response.json()
                    self.assertTrue(result['medicine_lookup_withheld'])
                    self.assertEqual(result['medicine_lookup_status'], 'urgent_review')
                    self.assertEqual(result['medicines'], [])

    @staticmethod
    def context(**changes):
        return {'age': 37, 'indication': 'headache', 'duration_days': 1,
                'mild_and_stable': True, 'pregnant_or_breastfeeding': False,
                'daily_alcohol_drinks': 0, 'allergies': [], 'current_medications': [],
                'conditions': [], **changes}

    def medicine_check(self, symptoms, context=None, history=None):
        payload = {'symptoms': symptoms, 'medicine_limit': 10, 'medical_history': history or []}
        if context is not None:
            payload['medication_context'] = context
        response = self.client.post('/v2/medicine-lookup', json=payload)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_medicine_reference_and_fail_closed_contexts(self):
        text = 'I have a mild familiar headache today and would like temporary relief for the pain.'
        with patch.object(app.state.urgency, 'rank', return_value=[('Routine', .9)]):
            result = self.medicine_check(text, self.context())
            medicine, = result['medicines']
            self.assertEqual(medicine['matched_passage'], 'headache')
            self.assertEqual(medicine['source']['label'], 'DailyMed')
            self.assertEqual(medicine['source']['structured_label'], 'openFDA')
            self.assertTrue(medicine['warnings'])
            inputs = [
                (None, [], None),
                ({'indication': 'headache'}, [], None),
                (self.context(current_medications=None), [], None),
                (self.context(indication='backache'), [], None),
                (self.context(pregnant_or_breastfeeding=True), [], 'pregnancy_or_breastfeeding'),
                (self.context(age=9), [], 'age_outside_reviewed_scope'),
                (self.context(allergies=['paracetamol']), [], 'allergy_requires_ingredient_review'),
                (self.context(current_medications=['warfarin']), [], 'label_warfarin_interaction'),
                (self.context(current_medications=['Tylenol Cold']), [], 'possible_duplicate_active_ingredient'),
                (self.context(current_medications=['unknown tablet']), [], 'other_drugs_require_interaction_review'),
                (self.context(), ['cirrhosis'], 'label_liver_disease_warning'),
                (self.context(conditions=['diabetes']), [], 'medical_history_requires_review'),
                (self.context(daily_alcohol_drinks=3), [], 'label_alcohol_warning'),
            ]
            for context, history, reason in inputs:
                with self.subTest(context=context, history=history):
                    result = self.medicine_check(text, context, history)
                    self.assertEqual(result['medicines'], [])
                    if reason:
                        self.assertIn(reason, result['medicine_safety_reasons'])

    def test_public_medicine_label_directory(self):
        result = self.client.get('/v2/medicine-labels', params=[
            ('symptom', 'Fever'), ('symptom', 'cold'), ('symptom', 'mild headache'),
            ('symptom', 'productive cough'), ('symptom', 'dry nose'), ('symptom', 'chest pain'),
            ('symptom', 'heartburn'), ('symptom', 'occasional constipation'), ('symptom', 'gas and bloating'),
        ])
        self.assertEqual(result.status_code, 200)
        body = result.json()
        self.assertTrue(body['reference_only'])
        records = {entry['symptom']: entry for entry in body['results']}
        self.assertEqual(records['fever']['label_references'][0]['ingredient'], 'Acetaminophen (paracetamol)')
        self.assertEqual(records['headache']['label_references'][0]['label_use'], 'headache')
        self.assertEqual(records['cold']['label_references'], [])
        self.assertTrue(records['cold']['guidance_sources'])
        self.assertEqual(records['cough with mucus']['label_references'][0]['ingredient'], 'Guaifenesin')
        self.assertEqual(records['dry nose']['label_references'][0]['form'], 'nasal spray')
        self.assertEqual(records['chest pain']['status'], 'no_label_match')
        self.assertEqual(records['heartburn']['label_references'][0]['ingredient'], 'Famotidine')
        self.assertEqual(records['occasional constipation']['label_references'][0]['ingredient'], 'Polyethylene glycol 3350')
        self.assertEqual(records['gas and bloating']['label_references'][0]['ingredient'], 'Simethicone')

    def test_headache_lookup_without_diagnosis_or_manual_indication(self):
        payload = {'symptoms': 'I have a mild headache since morning.'}
        missing = self.client.post('/v2/assess', json=payload).json()
        self.assertEqual(missing['medicine_lookup_status'], 'incomplete_safety_context')
        self.assertIn('current_medications', missing['medicine_missing_context'])
        self.assertNotIn('indication', missing['medicine_missing_context'])
        self.assertEqual(missing['medicines'], [])

        context = self.context(duration_days=0.5)
        context.pop('indication')
        payload['medication_context'] = context
        for route in ('/v2/assess', '/v2/predict'):
            response = self.client.post(route, json=payload)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result['disease_matches'], [])
            self.assertEqual(result['medicine_lookup_status'], 'otc_label_reference')
            self.assertEqual(result['medicine_matched_indication'], 'headache')
            medicine, = result['medicines']
            self.assertIn('acetaminophen', medicine['medicine'])

    def test_febrile_rash_keeps_urgent_warning_and_withholds_medicine(self):
        response = self.client.post('/v2/assess', json={
            'symptoms': ('For three days I have had a high temperature and a pounding headache. '
                         'My eyes hurt, my joints and muscles ache, and a rash has appeared.'),
            'medication_context': self.context(indication='fever and body pain', duration_days=3,
                                               mild_and_stable=False),
            'medicine_limit': 2,
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn(result['severity_warning']['predicted_urgency'], ('Urgent', 'Emergency'))
        self.assertNotEqual(result['disease_decision']['status'], 'possible_everyday_response')
        self.assertEqual(result['medicine_lookup_status'], 'urgent_review')
        self.assertEqual(result['medicines'], [])

    def test_held_out_text_abstention(self):
        cases = (
            'I woke feeling groggy after an overnight flight and I am otherwise well.',
            'My nose has been drippy since yesterday but it is already easing up.',
            'Aches.',
            'Will you write me a new prescription for antibiotics?',
            'My partner seems to be gasping and cannot speak clearly.',
        )
        for symptoms in cases:
            with self.subTest(symptoms=symptoms):
                self.assertEqual(self.medicine_check(symptoms)['medicines'], [])


    def test_v3_patient_candidate_route(self):
        self.assertGreater(self.client.get('/v3/health').json()['patient_case_labels'], 0)
        response = self.client.post('/v3/assess', json={
            'symptoms': 'Burning when urinating, frequent urge and lower abdominal pressure.',
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['disease_search_scope'], 'research_patient_cases')
        self.assertEqual(result['disease_score_type'], 'reciprocal_rank_fusion')
        self.assertIn('severity_warning', result)
        self.assertEqual(result['medicines'], [])

    def test_v3_fever_and_cold_passes_label_references_without_a_diagnosis(self):
        for route in ('/v3/assess', '/v3/predict'):
            with self.subTest(route=route):
                response = self.client.post(route, json={'symptoms': 'fever and cold'})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result['disease_matches'], [])
                self.assertEqual(result['medicines'], [])
                references = {row['symptom']: row for row in result['symptom_relief_references']}
                label, = references['fever']['label_references']
                self.assertEqual(label['ingredient'], 'Acetaminophen (paracetamol)')
                self.assertIn('do_not_use', label['warnings'])
                self.assertTrue(references['fever']['reference_only'])
                self.assertEqual(references['cold']['label_references'], [])
                self.assertTrue(references['cold']['guidance_sources'])

    def test_v3_label_lookup_respects_context_and_does_not_match_negation(self):
        cases = (
            {'symptoms': 'No fever and cold'},
            {'symptoms': 'fever and cold', 'medical_history': ['liver disease']},
            {'symptoms': 'fever and cold', 'medication_context': {'allergies': ['acetaminophen']}},
            {'symptoms': 'fever and cold', 'medication_context': {'mild_and_stable': False}},
            {'symptoms': ('High fever, severe headache, pain behind the eyes, joint pain, '
                          'muscle pain, nausea and skin rash for 3 days.')},
        )
        for payload in cases:
            with self.subTest(payload=payload):
                response = self.client.post('/v3/assess', json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()['symptom_relief_references'], [])

        with patch.object(app.state.urgency, 'rank', return_value=[('Urgent', .9)]):
            response = self.client.post('/v3/assess', json={'symptoms': 'fever and cold'})
            result = response.json()
            self.assertEqual(result['medicine_lookup_status'], 'urgent_review')
            self.assertEqual(result['symptom_relief_references'], [])

    def test_v3_trained_lookup_handles_natural_language_fever_and_cold(self):
        description = "Since waking up today I've had a mild fever and a common cold."
        response = self.client.post('/v3/assess', json={'symptoms': description})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual([row['symptom'] for row in result['symptom_relief_references']], ['fever', 'cold'])

        response = self.client.post('/v3/assess', json={
            'symptoms': 'I am having a fever and my breathing is suddenly very difficult.',
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['medicine_lookup_status'], 'urgent_review')
        self.assertEqual(result['symptom_relief_references'], [])

    def test_v4_routes_and_classifier_isolation(self):
        health = self.client.get('/v4/health').json()
        self.assertGreater(health['prototypes'], health['labels'])
        payload = {'symptoms': 'Burning when urinating, frequent urge and lower abdominal pressure.'}
        with patch.object(app.state.patient_cases, 'assess', side_effect=AssertionError):
            result = self.client.post('/v4/predict', json=payload).json()
            self.assertEqual(result, self.client.post('/v4/assess', json=payload).json())
        self.assertEqual(result['disease_score_type'], 'max_prototype_cosine')
        self.assertEqual(result['disease_search_scope'], 'research_differential_prototypes')
        self.assertIn('severity_warning', result)
        self.assertIn('symptom_relief_references', result)
        for match in result['disease_matches']:
            self.assertGreaterEqual(match['ranking_score'], match['threshold'])
        self.assertEqual(self.client.post('/v4/predict', json={'symptoms': ' '}).status_code, 422)

    def test_v4_urgent_review_blocks_references(self):
        with patch.object(app.state.urgency, 'rank', return_value=[('Urgent', .9)]):
            result = self.client.post('/v4/predict', json={'symptoms': 'fever and cold'}).json()
        self.assertEqual(result['medicine_lookup_status'], 'urgent_review')
        self.assertEqual(result['symptom_relief_references'], [])
        self.assertEqual(result['medicines'], [])
