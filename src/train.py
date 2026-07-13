"""
train.py
--------
Trains the GPT model on data/input.txt (character-level language modeling)
and periodically reports train/val loss. Saves a checkpoint and a loss-curve
plot to outputs/.

Run:
    python src/train.py --steps 2000
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, GPTConfig  # noqa: E402
from tokenizer import CharTokenizer  # noqa: E402


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Samples a random batch of (input, target) sequences. Targets are the
    input shifted by one position — standard next-token-prediction setup."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, device, eval_iters=50):
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    text = Path(args.data_path).read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    print(f"Vocab size: {tokenizer.vocab_size} unique characters")

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(data))
    train_data, val_data = data[:split_idx], data[split_idx:]
    print(f"Train tokens: {len(train_data)} | Val tokens: {len(val_data)}")

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    print(f"Model parameters: {model.num_params():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    Path("outputs").mkdir(exist_ok=True)
    tokenizer.save("outputs/vocab.json")

    history = {"step": [], "train_loss": [], "val_loss": []}
    start = time.time()

    for step in range(args.steps + 1):
        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(
                model, train_data, val_data, args.block_size, args.batch_size, device
            )
            elapsed = time.time() - start
            print(
                f"step {step:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | {elapsed:.1f}s elapsed"
            )
            history["step"].append(step)
            history["train_loss"].append(losses["train"])
            history["val_loss"].append(losses["val"])

        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(
        {"model_state_dict": model.state_dict(), "config": config},
        "outputs/checkpoint.pt",
    )
    print("Saved checkpoint to outputs/checkpoint.pt")

    try:
        import matplotlib.pyplot as plt

        plt.plot(history["step"], history["train_loss"], label="train")
        plt.plot(history["step"], history["val_loss"], label="val")
        plt.xlabel("step")
        plt.ylabel("cross-entropy loss")
        plt.title("Mini-GPT training curve")
        plt.legend()
        plt.savefig("outputs/loss_curve.png", dpi=120, bbox_inches="tight")
        print("Saved loss curve to outputs/loss_curve.png")
    except ImportError:
        print("matplotlib not installed, skipping loss curve plot")

    # Generate a short sample so you can see the model's output at this checkpoint.
    print("\nSample generation after training:")
    context = torch.zeros((1, 1), dtype=torch.long, device=device)  # start token = index 0
    generated = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=40)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/input.txt")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    main(args)
