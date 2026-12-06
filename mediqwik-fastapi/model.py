import json
import re
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

DATA_DIR = Path(__file__).resolve().parent / 'data'
MODEL_PROTOTYPES = 4


def read_cases(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    return [(row['input_text'], row['output_text'].strip().casefold()) for row in rows]


def text_key(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def distinct_cases(rows, excluded=()):
    seen = set(excluded)
    unique = []
    for text, label in rows:
        key = text_key(text)
        if key and key not in seen:
            unique.append((text, label))
            seen.add(key)
    return unique


class CosineDifferential:
    def __init__(self, prototype_count):
        self.prototype_count = prototype_count
        self.vectorizer = FeatureUnion([
            ('words', TfidfVectorizer(ngram_range=(1, 2), stop_words='english', sublinear_tf=True)),
            ('characters', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ])

    def fit(self, cases):
        texts, targets = zip(*cases)
        features = normalize(self.vectorizer.fit_transform(texts))
        targets = np.array(targets)
        self.labels = np.unique(targets)
        self.centers = []
        with threadpool_limits(limits=2):
            for label in self.labels:
                examples = features[targets == label]
                if self.prototype_count == 1:
                    centers = np.asarray(examples.mean(axis=0))
                else:
                    centers = KMeans(n_clusters=min(self.prototype_count, examples.shape[0]),
                                     n_init=5, random_state=42).fit(examples).cluster_centers_
                self.centers.append(normalize(centers))
        return self

    def rank(self, texts):
        features = normalize(self.vectorizer.transform(texts))
        scores = np.column_stack([(features @ centers.T).max(axis=1) for centers in self.centers])
        order = np.argsort(-scores, axis=1, kind='stable')
        return [[(str(self.labels[index]), float(row[index])) for index in indices if row[index] > 0]
                for row, indices in zip(scores, order)]


def train_model():
    cases = distinct_cases(read_cases(DATA_DIR / 'gretel_train.jsonl'))
    return CosineDifferential(MODEL_PROTOTYPES).fit(cases)


def evaluate(model, cases):
    texts, targets = zip(*cases)
    ranks = [[name for name, _ in row] for row in model.rank(texts)]
    first = [row[0] if row else '' for row in ranks]
    per_disease = {}
    for label in model.labels:
        matching = [row for row, target in zip(ranks, targets) if target == label]
        per_disease[str(label)] = {
            'cases': len(matching),
            'top1_hits': sum(row[:1] == [label] for row in matching),
            'top3_hits': sum(label in row[:3] for row in matching),
        }
    return {
        'cases': len(cases),
        'top1': float(np.mean(np.array(first) == np.array(targets))),
        'top3': float(np.mean([target in row[:3] for target, row in zip(targets, ranks)])),
        'macro_f1': f1_score(targets, first, labels=model.labels, average='macro', zero_division=0),
        'per_disease': per_disease,
    }


def run_text_benchmark(train_path, test_path):
    all_train = distinct_cases(read_cases(train_path))
    test_raw = read_cases(test_path)
    test = distinct_cases(test_raw, [text_key(text) for text, _ in all_train])
    fit, validation = train_test_split(all_train, test_size=0.25, random_state=42,
                                       stratify=[label for _, label in all_train])
    validation_metrics = {count: evaluate(CosineDifferential(count).fit(fit), validation)
                          for count in (1, 2, 4, 6)}
    selected = max((2, 4, 6), key=lambda count: validation_metrics[count]['top1'])
    baseline = CosineDifferential(1).fit(all_train)
    model = CosineDifferential(selected).fit(all_train)
    probes = [
        'I am thirsty all the time, urinating often, and losing weight without trying.',
        'Very thirsty, pee all night, blurry vision and fatigue.',
        'Burning when urinating, frequent urge and lower abdominal pressure.',
        'Sneezing, runny nose and itchy watery eyes after dust exposure.',
        'I have not been thirsty and am not urinating more than usual.',
        'I twisted my ankle while running and it is swollen.',
        'aaaaaaaaa',
    ]
    return model, {
        'validation': validation_metrics,
        'selected_prototypes': selected,
        'test_rows_filtered': len(test_raw) - len(test),
        'baseline_test': evaluate(baseline, test),
        'multi_prototype_test': evaluate(model, test),
        'example_rankings': dict(zip(probes, [row[:3] for row in model.rank(probes)])),
    }


if __name__ == '__main__':
    _, report = run_text_benchmark(DATA_DIR / 'gretel_train.jsonl', DATA_DIR / 'gretel_test.jsonl')
    print(json.dumps(report, indent=2))
