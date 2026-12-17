"""Fit and evaluate the V3 current-symptom mention classifier."""
import json

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

from shared.model import SentenceEncoder
from shared.paths import ARTIFACTS, DATA
from v2.symptom_labels import SymptomLabelDirectory
from v3.symptom_mentions import SURFACE_FORMS, SymptomMentions, context_features


def examples(templates, terms, split):
    rows = []
    for active, outcome in ((True, 'positive'), (False, 'negative')):
        for template in templates[f'{split}_{outcome}']:
            before, after = template.split('{}')
            rows.extend((SymptomMentions.mark(before, after, term).casefold(), active) for term in terms)
    for index, term in enumerate(terms):
        other = terms[(index + 3) % len(terms)]
        if split == 'train':
            rows.extend((
                (SymptomMentions.mark('', f'and {other}', term), True),
                (SymptomMentions.mark(f'{other} and', '', term), True),
                (SymptomMentions.mark('no', f'and {other}', term), False),
                (SymptomMentions.mark(f'no {other} and', '', term), False),
                (SymptomMentions.mark(f'i have {other} but no', '.', term), False),
                (SymptomMentions.mark('i have', f'but no {other}.', term), True),
                (SymptomMentions.mark('i do not have', f'; i do have {other}.', term), False),
                (SymptomMentions.mark(f'i do not have {other}; i do have', '.', term), True),
                (SymptomMentions.mark(f'{other} is still here, but my', 'has gone away.', term), False),
                (SymptomMentions.mark('my', f'is still here, but my {other} has gone away.', term), True),
            ))
        else:
            rows.extend((
                (SymptomMentions.mark(f'i am still experiencing {other}, without', '.', term), False),
                (SymptomMentions.mark('i am still experiencing', f', without {other}.', term), True),
            ))
    return rows


def embed(encoder, examples):
    texts = [text for text, _ in examples]
    vectors = np.vstack([encoder.embed(texts[i:i + 24]) for i in range(0, len(texts), 24)])
    return vectors, np.array([target for _, target in examples])


def contexts(examples):
    return [{feature: 1 for feature in context_features(text)} for text, _ in examples]


def main():
    templates = json.loads((DATA / 'v3_symptom_mention_examples.json').read_bytes())
    benchmark = json.loads((DATA / 'v3_symptom_mention_benchmark.json').read_bytes())['cases']
    directory = SymptomLabelDirectory()
    terms = list(dict.fromkeys([*directory.supported_symptoms, *SURFACE_FORMS]))
    train = examples(templates, terms, 'train')
    calibration = examples(templates, terms, 'calibration')
    assert {text for text, _ in train}.isdisjoint(text for text, _ in calibration)
    encoder = SentenceEncoder(ARTIFACTS / 'biomed_encoder')
    x, y = embed(encoder, train)
    validation_x, validation_y = embed(encoder, calibration)
    dimensions = x.shape[1]
    vectorizer = DictVectorizer()
    x = hstack((x * 2, vectorizer.fit_transform(contexts(train))), format='csr')
    validation_x = hstack((validation_x * 2, vectorizer.transform(contexts(calibration))), format='csr')
    with threadpool_limits(limits=2):
        model = LogisticRegression(C=3, max_iter=500, random_state=42).fit(x, y)
    scores = model.decision_function(validation_x)
    thresholds = [(fbeta_score(validation_y, scores >= threshold, beta=0.5), threshold)
                  for threshold in np.unique(scores)
                  if precision_score(validation_y, scores >= threshold, zero_division=0) >= 0.95]
    if not thresholds:
        raise ValueError('No usable threshold for the symptom mention classifier')
    _, threshold = max(thresholds)
    np.savez_compressed(ARTIFACTS / 'v3_symptom_mentions.npz',
                        embedding_weights=(model.coef_[0, :dimensions] * 2).astype(np.float32),
                        context_terms=vectorizer.get_feature_names_out().astype(str),
                        context_weights=model.coef_[0, dimensions:].astype(np.float32),
                        bias=model.intercept_[0], threshold=threshold)

    detector = SymptomMentions(encoder, directory.supported_symptoms)
    results = [dict(case, predicted=detector.find(case['text'])) for case in benchmark]
    false_positive = sum(len(set(row['predicted']) - set(row['expected'])) for row in results)
    false_negative = sum(len(set(row['expected']) - set(row['predicted'])) for row in results)
    report = {
        'data_type': 'authored synthetic context templates and challenge inputs',
        'training_examples': len(train),
        'calibration_examples': len(calibration),
        'calibration_precision': float(precision_score(validation_y, scores >= threshold)),
        'calibration_recall': float(recall_score(validation_y, scores >= threshold)),
        'challenge_cases': len(results),
        'challenge_exact_matches': sum(set(row['predicted']) == set(row['expected']) for row in results),
        'challenge_false_positive_mentions': false_positive,
        'challenge_false_negative_mentions': false_negative,
        'challenge_results': results,
    }
    (ARTIFACTS / 'v3_symptom_mention_evaluation.json').write_text(json.dumps(report, indent=2) + '\n',
                                                               encoding='utf-8')
    print({key: value for key, value in report.items() if key != 'challenge_results'})


if __name__ == '__main__':
    main()
