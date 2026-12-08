import unittest

from fastapi.testclient import TestClient

from main import app


class ApiTest(unittest.TestCase):
    def test_embedding_model_and_prediction(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/health').json(), {'status': 'ok'})
            info = client.get('/conditions').json()
            self.assertEqual(info['encoder'], 'sentence-transformers/all-MiniLM-L6-v2')
            self.assertGreater(info['prototypes_per_condition'], 1)
            self.assertEqual(len(info['conditions']), 22)

            response = client.post('/predict', json={
                'symptoms': 'Burning when urinating, frequent urge and lower abdominal pressure.',
            })
            self.assertEqual(response.status_code, 200)
            matches = response.json()['predictions']
            self.assertEqual(len(matches), 3)
            self.assertEqual(matches[0]['condition'], 'urinary tract infection')
            scores = [match['cosine_similarity'] for match in matches]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertEqual(client.post('/predict', json={'symptoms': '  '}).status_code, 422)

    def test_assessment_with_medical_history(self):
        with TestClient(app) as client:
            payload = {
                'symptoms': 'My nose is blocked and stuffy from a cold.',
                'medical_history': ['diabetes', 'heart disease'],
                'medicine_limit': 1,
            }
            response = client.post('/assess', json=payload)
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result['confidence_type'], 'uncalibrated_cosine_similarity')
            self.assertEqual(len(result['disease_matches']), 3)
            self.assertIn('warning', result['severity_warning'])
            self.assertIn('confidence', result['severity_warning'])
            medicine, = result['medicines']
            self.assertIn('pseudoephedrine', medicine['medicine'].lower())
            self.assertIn('confidence', medicine)
            warning_text = ' '.join(match['text'] for match in medicine['history_warning_matches']).lower()
            self.assertIn('diabetes', warning_text)
            self.assertIn('heart disease', warning_text)
            payload.pop('medical_history')
            medicine, = client.post('/assess', json=payload).json()['medicines']
            self.assertTrue(medicine['warnings'])
            self.assertEqual(medicine['history_warning_matches'], [])
