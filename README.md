# Mini-GPT — A Transformer Language Model Built From Scratch

A GPT-style decoder-only transformer, implemented from first principles in
PyTorch (no `transformers` library, no pretrained weights) and trained on the
classic [tiny-shakespeare](https://github.com/karpathy/char-rnn) corpus to
generate Shakespeare-esque text, one character at a time.

## Why this project is a stronger portfolio piece than "call a pretrained model"

Most beginner NLP projects fine-tune or prompt an existing model. This one
implements the architecture itself:

- **Multi-head causal self-attention** — the actual scaled dot-product
  attention mechanism, including the causal mask that makes the model
  autoregressive.
- **Transformer blocks** — pre-norm residual connections around attention
  and a position-wise MLP, the same structural pattern used in GPT-2/3/4.
- **A full training loop** — batching, cross-entropy loss, AdamW, train/val
  split, loss curves.
- **Autoregressive generation** — temperature and top-k sampling.

This demonstrates you understand *what's inside* an LLM, which is exactly
what a master's program wants to see beyond "knows how to call an API."

## Architecture

```
input text
    │
    ▼
character tokenizer  (each unique char → integer id)
    │
    ▼
token embedding + learned positional embedding
    │
    ▼
┌─────────────────────────────┐
│  Transformer Block  × N     │
│  ┌────────────────────────┐ │
│  │ LayerNorm              │ │
│  │ Causal Self-Attention  │ │  ← position i attends only to positions ≤ i
│  │ + residual             │ │
│  ├────────────────────────┤ │
│  │ LayerNorm              │ │
│  │ MLP (GELU)              │ │
│  │ + residual             │ │
│  └────────────────────────┘ │
└─────────────────────────────┘
    │
    ▼
final LayerNorm → linear head → logits over vocabulary
    │
    ▼
softmax + sampling → next character
```

## Setup

```bash
pip install -r requirements.txt
```

`data/input.txt` (the tiny-shakespeare corpus, ~1M characters) is already
included, so you can train immediately.

## Train

```bash
python src/train.py --steps 2000
```

Default config is intentionally small (4 layers, 4 heads, 128-dim embeddings,
~110K parameters) so it trains on a CPU in a reasonable time. Roughly:

| steps | approx. time (CPU) | what to expect |
|-------|--------------------|-----------------|
| 300   | ~20s               | loss ~2.5, mostly gibberish with word-like shapes |
| 2000  | ~3–5 min           | loss ~1.6–1.8, recognizable words, some structure |
| 5000+ | ~10–15 min         | loss ~1.4–1.5, coherent-ish Shakespeare style |

These are real numbers from a 300-step run on this machine — train loss went
4.18 → 2.94 → 2.67 → 2.57 over 300 steps, and validation loss tracked train
loss closely (no overfitting yet). Run it longer for better output; a loss
curve (`outputs/loss_curve.png`) and checkpoint (`outputs/checkpoint.pt`) are
saved automatically.

## Generate text

```bash
python src/generate.py --prompt "ROMEO:" --length 300 --temperature 0.8
```

Lower `--temperature` (e.g. 0.5) for safer, more repetitive text; higher
(e.g. 1.2) for more chaotic, creative output. `--top_k` restricts sampling to
the k most likely next characters, which reduces nonsense outputs.

## Run the tests

```bash
python -m pytest tests/
```

`test_causal_mask_blocks_future` is worth reading — it doesn't just check
that the code runs, it verifies the mathematical property that makes the
model valid: changing a future token must not change predictions at earlier
positions.

## What to say about it in an interview

Be ready to explain:
- Why attention scores are divided by `sqrt(head_dim)` (keeps the dot
  products from growing too large in magnitude as dimension increases,
  which would push softmax into a near one-hot regime and kill gradients).
- Why the causal mask is necessary for language modeling but not for, say,
  BERT-style encoders.
- Why pre-norm (LayerNorm before attention/MLP, not after) trains more
  stably than the original post-norm transformer.
- What character-level tokenization trades off against subword (BPE)
  tokenization — smaller vocabulary and no out-of-vocabulary tokens, but
  much longer sequences for the same text and a harder learning problem.
- Why train and val loss are close together here, and what you'd expect to
  see (val loss rising while train loss keeps falling) if the model started
  overfitting.

## Project structure

```
mini-gpt/
├── data/input.txt        # tiny-shakespeare corpus
├── src/
│   ├── tokenizer.py       # character-level tokenizer
│   ├── model.py           # attention, transformer blocks, GPT model
│   ├── train.py           # training loop + loss curve + checkpoint
│   └── generate.py        # load checkpoint, sample text
├── tests/
│   └── test_model.py      # shape tests + causal-mask correctness test
└── outputs/                # checkpoint.pt, vocab.json, loss_curve.png (generated)
```

## Ideas to extend (great for showing initiative)

- Swap the character tokenizer for a BPE tokenizer (e.g. `tiktoken`) and
  compare training dynamics.
- Add learning-rate warmup + cosine decay, which is what real GPT training
  recipes use.
- Try rotary positional embeddings (RoPE) instead of learned absolute
  positions, and compare.
- Scale up `n_layer`/`n_embd`/`block_size` and train longer (ideally with a
  GPU) — measure how loss and sample quality change with model size,
  which is a small taste of scaling-law experiments.
- Add KV-caching to `generate()` so long generations don't recompute
  attention over the whole context every step.
