"""
tokenizer.py
------------
A minimal character-level tokenizer. Each unique character in the training
corpus becomes one token. This keeps the project self-contained (no
subword-tokenizer training or external vocab files needed) while still
demonstrating the full text -> integers -> model -> text loop.

For a stronger portfolio project, you could swap this for a byte-pair
encoding (BPE) tokenizer (see "Ideas to extend" in the README) — the rest of
the codebase (model, training loop) doesn't need to change, only this file
and the vocab_size passed into the model.
"""

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str):
        Path(path).write_text(json.dumps(self.stoi), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        stoi = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls.__new__(cls)
        tok.stoi = stoi
        tok.itos = {int(i): ch for ch, i in stoi.items()}
        tok.vocab_size = len(stoi)
        return tok
