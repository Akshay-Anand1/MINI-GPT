"""
Tests for the model architecture in src/model.py.

These aren't just "does it run" checks — test_causal_mask_blocks_future
specifically verifies the model can't cheat by looking at future tokens,
which is the property that makes autoregressive generation valid. This is
exactly the kind of test an interviewer might ask you to write.

Run:
    python -m pytest tests/
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from model import GPT, GPTConfig  # noqa: E402


def make_tiny_model():
    config = GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, n_embd=8, dropout=0.0)
    return GPT(config), config


def test_output_shape():
    model, config = make_tiny_model()
    idx = torch.randint(0, config.vocab_size, (4, 10))
    logits, loss = model(idx)
    assert logits.shape == (4, 10, config.vocab_size)
    assert loss is None  # no targets passed


def test_loss_computed_when_targets_given():
    model, config = make_tiny_model()
    idx = torch.randint(0, config.vocab_size, (4, 10))
    targets = torch.randint(0, config.vocab_size, (4, 10))
    logits, loss = model(idx, targets)
    assert loss is not None
    assert loss.item() > 0


def test_causal_mask_blocks_future():
    """
    If the model is truly causal, changing a FUTURE token should not change
    the logits at an EARLIER position. We test this directly rather than
    trusting the mask code is correct.
    """
    model, config = make_tiny_model()
    model.eval()

    idx = torch.randint(0, config.vocab_size, (1, 10))
    logits_a, _ = model(idx)

    idx_modified = idx.clone()
    idx_modified[0, -1] = (idx_modified[0, -1] + 1) % config.vocab_size  # change last token
    logits_b, _ = model(idx_modified)

    # Logits at every position EXCEPT the last should be identical, since
    # position i can only attend to positions <= i.
    assert torch.allclose(logits_a[:, :-1, :], logits_b[:, :-1, :], atol=1e-5)
    # The last position's logits SHOULD differ, since we changed its own input.
    assert not torch.allclose(logits_a[:, -1, :], logits_b[:, -1, :], atol=1e-5)


def test_generate_produces_correct_length():
    model, config = make_tiny_model()
    context = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(context, max_new_tokens=5)
    assert out.shape == (1, 6)  # original 1 token + 5 generated


if __name__ == "__main__":
    test_output_shape()
    test_loss_computed_when_targets_given()
    test_causal_mask_blocks_future()
    test_generate_produces_correct_length()
    print("All model tests passed.")
