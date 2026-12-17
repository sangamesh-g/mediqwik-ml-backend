import unittest
from unittest.mock import Mock

import numpy as np

from v4.classifier import PrototypeClassifier


class PrototypeTest(unittest.TestCase):
    def setUp(self):
        search = Mock()
        search.encoder.embed.return_value = np.array([[1., 0.]])
        search.decision.classify.return_value = {'status': 'consider_condition_candidates'}
        self.model = PrototypeClassifier(search)
        self.model.labels = ['a', 'b', 'c', 'd']
        self.model.sources = [['fixture']] * 4
        self.model.centers = np.array([[0., 1.], [.8, .6], [1., 0.], [.6, .8], [.8, .6]])
        self.model.offsets = np.array([0, 2, 3, 4])
        self.model.thresholds = np.array([.8, .9, .5, .7])

    def test_independent_thresholds_and_max_over_centers(self):
        _, matches = self.model.assess('fixture')
        self.assertEqual([m['condition'] for m in matches], ['b', 'a', 'd', 'c'])
        self.model.thresholds[:] = .95
        _, matches = self.model.assess('fixture')
        self.assertEqual([m['condition'] for m in matches], ['b'])

    def test_abstains_when_none_pass(self):
        self.model.search.encoder.embed.return_value = np.array([[-1., 0.]])
        decision, matches = self.model.assess('fixture')
        self.assertEqual(decision['status'], 'below_label_thresholds')
        self.assertEqual(matches, [])

    def test_evidence_gate_precedes_scoring(self):
        decision = {'status': 'escalate_review'}
        self.model.search.decision.classify.return_value = decision
        self.assertEqual(self.model.assess('fixture'), (decision, []))
