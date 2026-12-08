import torch
from transformers import AutoTokenizer

from .model import TINY_VOCAB


class TinyTokenizer:
    """Deterministic hashing tokenizer for offline tests."""

    def __call__(self, text, max_length=128, **_):
        import zlib
        ids = [101] + [1000 + zlib.crc32(w.encode()) % (TINY_VOCAB - 1000) for w in text.lower().split()]
        ids = ids[:max_length]
        pad = max_length - len(ids)
        return {"input_ids": torch.tensor([ids + [0] * pad]),
                "attention_mask": torch.tensor([[1] * len(ids) + [0] * pad])}


def get_tokenizer(name):
    return TinyTokenizer() if name == "tiny" else AutoTokenizer.from_pretrained(name)
