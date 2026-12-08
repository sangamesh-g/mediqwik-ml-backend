from pathlib import Path
import gzip

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
ENCODER_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
ENCODER_REVISION = '855bcf54d21334332f75db10bdd48970ff0ef547'


def normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


class SentenceEncoder:
    def __init__(self, source=ARTIFACTS / 'encoder'):
        self.tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id('[PAD]'))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        packed = source / 'model.onnx.gz'
        if packed.exists():
            with gzip.open(packed, 'rb') as stream:
                graph = stream.read()
        else:
            graph = str(source / 'model.onnx')
        self.session = ort.InferenceSession(graph, sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input_names = {node.name for node in self.session.get_inputs()}

    def infer(self, texts, output):
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.array([item.attention_mask for item in tokens], dtype=np.int64)
        inputs = {
            'input_ids': np.array([item.ids for item in tokens], dtype=np.int64),
            'attention_mask': mask,
            'token_type_ids': np.array([item.type_ids for item in tokens], dtype=np.int64),
        }
        return self.session.run([output], {name: inputs[name] for name in self.input_names})[0], mask

    def embed(self, texts):
        hidden, mask = self.infer(texts, 'last_hidden_state')
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return normalize(pooled.astype(np.float32))


class ResearchClassifier:
    """Serve the model selected on the validation partition using NumPy."""
    def __init__(self, task):
        with np.load(ARTIFACTS / f'{task}_research.npz', allow_pickle=False) as data:
            self.labels = data['classes']
            self.method = data['method'].item()
            self.weights = data['weights']
            self.bias = data['bias']
            self.centers = data['centers']
            self.offsets = np.r_[0, np.cumsum(data['counts'])[:-1]]
            self.temperature = data['temperature'].item()

    def rank(self, vector):
        if self.method == 'prototype':
            scores = np.maximum.reduceat(self.centers @ vector, self.offsets)
        else:
            scores = self.weights @ vector + self.bias
        exp = np.exp((scores - scores.max()) / self.temperature)
        probabilities = exp / exp.sum()
        return [(str(self.labels[i]), float(probabilities[i])) for i in np.argsort(-scores)]
