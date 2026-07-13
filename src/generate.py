"""
generate.py
-----------
Loads a trained checkpoint and generates text, optionally starting from a
prompt.

Run:
    python src/generate.py --prompt "ROMEO:" --length 300 --temperature 0.8
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT  # noqa: E402
from tokenizer import CharTokenizer  # noqa: E402


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = CharTokenizer.load(args.vocab_path)
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = GPT(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if args.prompt:
        context_ids = tokenizer.encode(args.prompt)
        context = torch.tensor([context_ids], dtype=torch.long, device=device)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=device)

    generated = model.generate(
        context, max_new_tokens=args.length, temperature=args.temperature, top_k=args.top_k
    )
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/checkpoint.pt")
    parser.add_argument("--vocab_path", default="outputs/vocab.json")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    args = parser.parse_args()
    main(args)
