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
