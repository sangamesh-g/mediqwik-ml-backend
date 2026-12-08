from pathlib import Path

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
    def __init__(self):
        source = ARTIFACTS / 'encoder'
        self.tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id('[PAD]'))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(source / 'model.onnx'), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.input_names = {node.name for node in self.session.get_inputs()}

    def embed(self, texts):
        tokens = self.tokenizer.encode_batch(texts)
        mask = np.array([item.attention_mask for item in tokens], dtype=np.int64)
        inputs = {
            'input_ids': np.array([item.ids for item in tokens], dtype=np.int64),
            'attention_mask': mask,
            'token_type_ids': np.array([item.type_ids for item in tokens], dtype=np.int64),
        }
        hidden = self.session.run(['last_hidden_state'], {name: inputs[name] for name in self.input_names})[0]
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return normalize(pooled.astype(np.float32))


class PrototypeClassifier:
    def __init__(self, labels, prototypes):
        self.labels = labels
        self.prototypes = prototypes

    def scores(self, embeddings):
        return np.einsum('bd,lpd->blp', embeddings, self.prototypes).max(axis=-1)

    def rank(self, embeddings):
        scores = self.scores(embeddings)
        order = np.argsort(-scores, axis=1, kind='stable')
        return [[(str(self.labels[index]), float(row[index])) for index in indices]
                for row, indices in zip(scores, order)]

    @classmethod
    def load(cls, filename='prototypes.npz'):
        with np.load(ARTIFACTS / filename, allow_pickle=False) as artifact:
            if artifact['encoder_revision'].item() != ENCODER_REVISION:
                raise ValueError('The classifier was trained with a different encoder revision')
            return cls(artifact['labels'], artifact['prototypes'])
