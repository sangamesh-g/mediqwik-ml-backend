"""Local sentence embeddings. Cache only explicitly designated training text."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Protocol

import numpy as np

from .algorithm import unit

DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"
WORKSPACE_HUB = Path(__file__).resolve().parents[1] / ".hf-cache" / "hub"


class Encoder(Protocol):
    identity: dict

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceEncoder:
    def __init__(self, model=DEFAULT_MODEL, revision=None, device="cpu", batch_size=32, cache=None):
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from sentence_transformers import SentenceTransformer
        import torch

        if device == "cpu":
            torch.set_num_threads(int(os.getenv("MEDIQWIK_THREADS", "4")))
        directory = Path(model)
        if not directory.is_dir():
            options = dict(revision=revision, local_files_only=True,
                           allow_patterns=["*.json", "*.txt", "model.safetensors"])
            cache_dirs = [None]
            if WORKSPACE_HUB.is_dir() and not (os.getenv("HF_HOME") or os.getenv("HF_HUB_CACHE")):
                cache_dirs.insert(0, WORKSPACE_HUB)
            for cache_dir in cache_dirs:
                try:
                    directory = Path(snapshot_download(model, cache_dir=cache_dir, **options))
                    break
                except LocalEntryNotFoundError:
                    continue
            else:
                raise RuntimeError(
                    f"Encoder {model} ({revision or 'default revision'}) is missing from the local "
                    "Hugging Face cache. Set HF_HOME to the directory containing the cached hub "
                    "or download the matching snapshot using the README setup steps."
                ) from None
        digest = hashlib.sha256()
        for file in sorted(directory.rglob("*")):
            if file.is_file() and file.suffix in {".safetensors", ".json", ".txt"}:
                digest.update(file.relative_to(directory).as_posix().encode())
                with file.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
        self.model = SentenceTransformer(str(directory), device=device, trust_remote_code=False,
                                         local_files_only=True, model_kwargs={"use_safetensors": True})
        self.identity = {"name": model, "revision": directory.name if "snapshots" in directory.parts
                         else revision, "digest": digest.hexdigest(),
                         "dimension": self.model.get_embedding_dimension(),
                         "representation": "overlapping-token-windows-v1"}
        self.batch_size = batch_size
        self.lock = Lock()
        self.cache = Path(cache) if cache else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def _windows(self, text):
        tokenizer = self.model.tokenizer
        limit = self.model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
        tokens = tokenizer(text, add_special_tokens=False, truncation=False,
                           return_offsets_mapping=True, verbose=False)["offset_mapping"]
        if len(tokens) <= limit:
            return [text]
        # Leave room for token boundaries to change when each window is tokenized again.
        width = limit - 12
        windows = []
        for start in range(0, len(tokens), width - 32):
            end = min(len(tokens), start + width)
            part = text[tokens[start][0]:tokens[end - 1][1]]
            if len(tokenizer(part, truncation=False, verbose=False)["input_ids"]) > self.model.max_seq_length:
                raise ValueError("Tokenizer window exceeds encoder limit")
            windows.append(part)
            if end == len(tokens):
                break
        return windows

    def encode(self, texts):
        if not texts:
            return np.empty((0, self.identity["dimension"]), dtype=np.float32)
        return self._encode(texts)

    def _encode(self, texts):
        output = []
        with self.lock:
            for start in range(0, len(texts), self.batch_size):
                parts = [self._windows(text) for text in texts[start:start + self.batch_size]]
                flat = [part for row in parts for part in row]
                vectors = self.model.encode(flat, batch_size=self.batch_size, normalize_embeddings=True,
                                            show_progress_bar=False, convert_to_numpy=True)
                offset = 0
                for row in parts:
                    output.append(vectors[offset:offset + len(row)].mean(axis=0))
                    offset += len(row)
        return unit(output)

    def encode_training(self, texts):
        if self.cache is None:
            return self.encode(texts)
        unique = list(dict.fromkeys(texts))
        output = {}
        missing = {}
        for text in unique:
            key = hashlib.sha256((repr(self.identity) + text).encode()).hexdigest()
            path = self.cache / (key + ".npy")
            if path.is_file():
                vector = np.load(path, allow_pickle=False)
                if vector.shape != (self.identity["dimension"],):
                    raise ValueError("Unexpected cache dimension")
                output[text] = vector
            else:
                missing[text] = path
        missing_items = list(missing.items())
        for start in range(0, len(missing_items), 512):
            items = missing_items[start:start + 512]
            for (text, path), vector in zip(items, self.encode([text for text, _ in items])):
                output[text] = vector
                with NamedTemporaryFile(dir=self.cache, delete=False) as temp:
                    np.save(temp, vector, allow_pickle=False)
                os.replace(temp.name, path)
        return unit([output[text] for text in texts])
