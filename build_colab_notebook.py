import json
from pathlib import Path
from textwrap import dedent


def cell(source, kind='code'):
    data = {'cell_type': kind, 'metadata': {}, 'source': dedent(source).strip().splitlines(True)}
    if kind == 'code':
        data.update(execution_count=None, outputs=[])
    return data


cells = [cell('''
    # Mediqwik differential diagnosis benchmark
    DDXPlus English v2 (CC BY 4.0), https://doi.org/10.6084/m9.figshare.22687585.v2.
    This experiment uses structured evidence codes and synthetic reference differentials.
    It does not validate patient-entered text, clinical diagnoses, triage, or treatment.
    Run from top to bottom on a Colab CPU runtime.
''', 'markdown'), cell('''
    from google.colab import auth
    auth.authenticate_user()
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    from pathlib import Path
    import hashlib
    import requests

    folder = '1OiJFb0EMH3qRPWr8B4ezWjZpKVYRTEI5'
    credentials, _ = google.auth.default()
    drive = build('drive', 'v3', credentials=credentials)
    local = Path('/content/ddxplus_english_v2')
    local.mkdir(exist_ok=True)
    manifest = requests.get('https://api.figshare.com/v2/articles/22687585/versions/2', timeout=60)
    manifest.raise_for_status()
    files = {entry['name']: entry for entry in manifest.json()['files']}
    names = ['release_evidences.json', 'release_conditions.json'] + [
        f'release_{split}_patients.zip' for split in ('train', 'validate', 'test')]

    def md5(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'md5').hexdigest()

    for name in names:
        entry = files[name]
        path = local / name
        expected = entry['computed_md5']
        if not path.exists() or md5(path) != expected:
            response = requests.get(entry['downloadUrl'], stream=True, timeout=120)
            response.raise_for_status()
            with path.open('wb') as output:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        if md5(path) != expected:
            raise ValueError(f'Checksum mismatch for {name}')
        matches = drive.files().list(
            q=f"'{folder}' in parents and name = '{name}' and trashed = false",
            fields='files(id,md5Checksum),nextPageToken', pageSize=100).execute()['files']
        verified = next((record for record in matches if record.get('md5Checksum') == expected), None)
        if verified is None:
            verified = drive.files().create(
                body={'name': name, 'parents': [folder]},
                media_body=MediaFileUpload(str(path), resumable=True),
                fields='id,md5Checksum').execute()
        assert verified['md5Checksum'] == expected
        print(name, verified['id'], expected, flush=True)
'''), cell('''
    import ast
    import json
    import zipfile
    import numpy as np
    import pandas as pd
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.metrics import average_precision_score, f1_score, recall_score
    from sklearn.preprocessing import MultiLabelBinarizer, normalize
    from threadpoolctl import threadpool_limits

    SEED = 42
    LIMITS = {'train': 40000, 'validate': 12000, 'test': 20000}

    def read_split(name, limit):
        with zipfile.ZipFile(local / f'release_{name}_patients.zip') as archive:
            members = [entry for entry in archive.infolist() if not entry.is_dir()]
            if len(members) != 1:
                raise ValueError(f'Unexpected patient archive layout for {name}')
            with archive.open(members[0]) as stream:
                frame = pd.read_csv(stream, usecols=['EVIDENCES', 'INITIAL_EVIDENCE',
                                                    'PATHOLOGY', 'DIFFERENTIAL_DIAGNOSIS'])
        frame = frame.sample(n=min(limit, len(frame)), random_state=SEED).copy()
        frame['signature'] = frame.EVIDENCES.map(lambda value: tuple(sorted(set(ast.literal_eval(value)))))
        return frame

    train, valid, test = [read_split(split, limit) for split, limit in LIMITS.items()]
    train_patterns = set(train.signature)
    valid = valid.loc[~valid.signature.isin(train_patterns)].drop_duplicates('signature')
    test = test.loc[~test.signature.isin(train_patterns | set(valid.signature))].drop_duplicates('signature')
    assert len(valid) and len(test)
    print('Sampled rows after evidence overlap filtering', len(train), len(valid), len(test))

    def target_labels(frame):
        return [set([primary]) | {label for label, weight in ast.literal_eval(reference) if weight > 0}
                for primary, reference in zip(frame.PATHOLOGY, frame.DIFFERENTIAL_DIAGNOSIS)]

    encoder = DictVectorizer(dtype=np.float32)
    def evidence_features(signatures):
        return ({token: 1.0 for token in signature} for signature in signatures)

    x_train = normalize(encoder.fit_transform(evidence_features(train.signature)))
    x_valid = normalize(encoder.transform(evidence_features(valid.signature)))
    x_test = normalize(encoder.transform(evidence_features(test.signature)))
    labels = MultiLabelBinarizer()
    y_train = labels.fit_transform(target_labels(train)).astype(bool)
    assert set().union(*target_labels(valid), *target_labels(test)) <= set(labels.classes_)
    y_valid = labels.transform(target_labels(valid)).astype(bool)
    y_test = labels.transform(target_labels(test)).astype(bool)
'''), cell('''
    def fit_prototypes(features, targets, count):
        prototypes = []
        with threadpool_limits(limits=2):
            for positives in targets.T:
                examples = features[positives]
                clusters = min(count, len(positives.nonzero()[0]))
                if clusters == 1:
                    centers = np.asarray(examples.mean(axis=0))
                else:
                    model = MiniBatchKMeans(n_clusters=clusters, n_init=3, random_state=SEED)
                    centers = model.fit(examples).cluster_centers_
                prototypes.append(normalize(centers))
        return prototypes

    def cosine_scores(features, prototypes):
        with threadpool_limits(limits=2):
            return np.column_stack([(features @ centers.T).max(axis=1) for centers in prototypes])

    def decisions(scores, features, threshold):
        return (scores >= threshold) & (features.getnnz(axis=1)[:, None] > 0)

    def tune_threshold(scores, features, target):
        return float(max(np.linspace(0.05, 0.95, 37), key=lambda threshold:
                         f1_score(target, decisions(scores, features, threshold), average='micro')))

    def evaluate(features, targets, pathology, prototypes, threshold):
        scores = cosine_scores(features, prototypes)
        accepted = features.getnnz(axis=1) > 0
        predicted = decisions(scores, features, threshold)
        ranks = np.argsort(-scores, axis=1, kind='stable')
        primary = np.searchsorted(labels.classes_, pathology)
        support = targets.sum(axis=0)
        return {
            'n': len(targets), 'threshold': threshold, 'coverage': float(predicted.any(axis=1).mean()),
            'primary_top1': float(((ranks[:, 0] == primary) & accepted).mean()),
            'primary_top3': float(((ranks[:, :3] == primary[:, None]).any(axis=1) & accepted).mean()),
            'micro_f1': f1_score(targets, predicted, average='micro', zero_division=0),
            'macro_f1': f1_score(targets, predicted, average='macro', zero_division=0),
            'micro_average_precision': average_precision_score(targets, scores, average='micro'),
            'label_recall': dict(zip(labels.classes_, recall_score(targets, predicted, average=None,
                                                                  zero_division=0).tolist())),
            'label_support': dict(zip(labels.classes_, support.astype(int).tolist())),
        }

    candidates = {}
    for count in (1, 3, 6):
        prototypes = fit_prototypes(x_train, y_train, count)
        scores = cosine_scores(x_valid, prototypes)
        threshold = tune_threshold(scores, x_valid, y_valid)
        result = evaluate(x_valid, y_valid, valid.PATHOLOGY.to_numpy(), prototypes, threshold)
        candidates[count] = (prototypes, threshold, result['micro_f1'])

    selected = max((3, 6), key=lambda count: candidates[count][2])
    results = {'validation_micro_f1_by_prototype_count': {k: pair[2] for k, pair in candidates.items()},
               'selected_prototype_count': selected}
    for count in (1, selected):
        prototypes, threshold, _ = candidates[count]
        results[f'test_{count}_prototypes'] = evaluate(x_test, y_test, test.PATHOLOGY.to_numpy(),
                                                        prototypes, threshold)
        initial = normalize(encoder.transform(evidence_features((token,) for token in test.INITIAL_EVIDENCE)))
        results[f'test_{count}_initial_evidence_only'] = evaluate(initial, y_test, test.PATHOLOGY.to_numpy(),
                                                                 prototypes, threshold)

    report = local / 'mediqwik_ddxplus_evaluation.json'
    report.write_text(json.dumps(results, indent=2), encoding='utf-8')
    uploaded = drive.files().create(body={'name': report.name, 'parents': [folder]},
                                    media_body=MediaFileUpload(str(report)), fields='id').execute()
    print('Drive report ID', uploaded['id'])
    print(json.dumps({name: {k: v for k, v in value.items() if not k.startswith('label_')}
                      if isinstance(value, dict) else value for name, value in results.items()}, indent=2))
'''), cell('''
    def predict_differential(evidence_codes):
        features = normalize(encoder.transform(evidence_features([evidence_codes])))
        prototypes, threshold, _ = candidates[selected]
        scores = cosine_scores(features, prototypes)
        accepted = decisions(scores, features, threshold)[0]
        ranked = np.argsort(-scores[0], kind='stable')
        return [(str(labels.classes_[index]), round(float(scores[0, index]), 4))
                for index in ranked if accepted[index]]

    assert predict_differential(['unknown_evidence_code']) == []
    for row in test.head(5).itertuples():
        print({'reference_primary': row.PATHOLOGY, 'predicted_differential': predict_differential(row.signature)})
''')]

for index, notebook_cell in enumerate(cells):
    notebook_cell['id'] = f'mediqwik-{index}'
    if notebook_cell['cell_type'] == 'code':
        compile(''.join(notebook_cell['source']), f'notebook cell {index}', 'exec')

Path('Mediqwik_DDXPlus_Colab.ipynb').write_text(json.dumps({
    'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 5,
}, indent=2), encoding='utf-8')
