import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parents[1] / 'mediqwik-fastapi' / 'data' / 'colab-urgency'


def embed(encoder, texts):
    texts = list(texts)
    return np.concatenate([encoder.embed(texts[i:i + 32]) for i in range(0, len(texts), 32)])


def fit_urgency(embeddings, targets, labels, count):
    with threadpool_limits(limits=2):
        centers = [KMeans(n_clusters=count, n_init=5, random_state=42).fit(
            embeddings[targets == label]).cluster_centers_ for label in labels]
    return PrototypeClassifier(labels, normalize(np.stack(centers)))


def setup_urgency(encoder):
    train, test = [pd.read_parquet(DATA / f'{name}-00000-of-00001.parquet') for name in ('train', 'validation')]
    for frame in (train, test):
        frame['key'] = frame.symptom_description.map(lambda text: ' '.join(re.findall(r'\w+', text.casefold())))
    train = train.drop_duplicates('key')
    original = len(test)
    test = test.loc[~test.key.isin(train.key)].drop_duplicates('key')
    x = embed(encoder, train.symptom_description)
    test_x = embed(encoder, test.symptom_description)
    y = train.urgency_level.to_numpy()
    labels = np.unique(y)
    fit_x, val_x, fit_y, val_y = train_test_split(x, y, test_size=.25, stratify=y, random_state=42)
    results = {}
    for count in (2, 4, 6):
        model = fit_urgency(fit_x, fit_y, labels, count)
        results[count] = f1_score(val_y, labels[model.scores(val_x).argmax(axis=1)], average='macro')
    selected = max(results, key=results.get)
    model = fit_urgency(x, y, labels, selected)
    scores = model.scores(test_x)
    predicted = labels[scores.argmax(axis=1)]
    report = {
        'held_out_cases': len(test), 'exact_duplicates_removed_from_holdout': original - len(test),
        'validation_macro_f1': results, 'prototypes_per_class': selected,
        'held_out_accuracy': accuracy_score(test.urgency_level, predicted),
        'held_out_macro_f1': f1_score(test.urgency_level, predicted, average='macro'),
        'class_metrics': classification_report(test.urgency_level, predicted, labels=labels,
                                              output_dict=True, zero_division=0),
        'label_order': labels.tolist(),
        'confusion_matrix': confusion_matrix(test.urgency_level, predicted, labels=labels).tolist(),
    }
    return model, report


class LabelLookup:
    WARNING_FIELDS = ('ask_doctor', 'ask_doctor_or_pharmacist', 'do_not_use', 'warnings',
                      'pregnancy_or_breast_feeding', 'drug_interactions', 'contraindications')

    def __init__(self, encoder, records):
        self.encoder = encoder
        self.records = records
        self.indications = embed(encoder, [' '.join(row['indications_and_usage']) for row in records])
        self.sections = [[(field, value) for field in self.WARNING_FIELDS for value in row.get(field, [])]
                         for row in records]
        self.warning_vectors = [embed(encoder, [value for _, value in sections]) for sections in self.sections]

    def lookup(self, symptoms, history=(), limit=3):
        scores = self.indications @ self.encoder.embed([symptoms])[0]
        history_vectors = embed(self.encoder, history) if history else []
        results = []
        for index in np.argsort(-scores)[:limit]:
            label = self.records[index]
            sections = self.sections[index]
            warnings = []
            for condition, vector in zip(history, history_vectors):
                closest = int((self.warning_vectors[index] @ vector).argmax())
                field, passage = sections[closest]
                warnings.append({'history': condition, 'label_section': field, 'passage': passage})
            results.append({
                'product': label['product'], 'label_url': label['label_url'],
                'indication_similarity': float(scores[index]), 'uses': label['indications_and_usage'],
                'history_matches': warnings, 'label_warnings': [
                    {'section': field, 'passage': passage} for field, passage in sections
                ],
            })
        return results


def check_lookup(lookup):
    cases = {
        'My nose is blocked and stuffy from a cold.': 'pseudoephedrine',
        'I have a headache and a fever.': 'acetaminophen',
        'I am coughing up thick mucus and my chest feels congested.': 'guaifenesin',
    }
    results = {}
    for symptoms, expected in cases.items():
        items = lookup.lookup(symptoms, limit=2)
        results[expected] = {'ranked_products': [item['product'] for item in items],
                             'expected_in_top_two': any(expected in item['product'].casefold() for item in items)}
    cases = ['diabetes', 'heart disease']
    rows = lookup.lookup('My nose is blocked and stuffy from a cold.', cases, limit=len(lookup.records))
    label = next(row for row in rows if 'pseudoephedrine' in row['product'].casefold())
    results['decongestant_warning_checks'] = {
        match['history']: {'mentioned_in_selected_passage': match['history'] in match['passage'].casefold(),
                           'section': match['label_section']}
        for match in label['history_matches']
    }
    return results
