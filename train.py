from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split

from gpt2lite import CharTokenizer, GPTConfig, TinyGPT
from gpt2lite.dataset import NextTokenDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small GPT-style character model.")
    parser.add_argument("--data_path", type=str, default="data/finance_corpus.txt")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_iters", type=int, default=300)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_prompt", type=str, default="in finance,")
    parser.add_argument("--sample_tokens", type=int, default=400)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: TinyGPT, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_count = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        _, loss = model(xb, yb)
        assert loss is not None
        total_loss += loss.item() * xb.size(0)
        total_count += xb.size(0)
    model.train()
    return total_loss / max(total_count, 1)


def make_plot(log_rows: list[dict[str, float]], out_path: Path) -> None:
    steps = [row["step"] for row in log_rows]
    train_losses = [row["train_loss"] for row in log_rows]
    val_losses = [row["val_loss"] for row in log_rows]

    plt.figure()
    plt.plot(steps, train_losses, label="train")
    plt.plot(steps, val_losses, label="validation")
    plt.xlabel("step")
    plt.ylabel("cross entropy loss")
    plt.title("TinyGPT training loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    # Small educational models often run faster on CPU with one thread in limited environments.
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    args = parse_args()
    set_seed(args.seed)

    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    checkpoint_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    text = data_path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.train_from_text(text)
    token_ids = tokenizer.encode(text)

    dataset = NextTokenDataset(token_ids, block_size=args.block_size)
    train_size = int(len(dataset) * args.train_ratio)
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = TinyGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    train_iter = iter(train_loader)
    log_rows: list[dict[str, float]] = []

    model.train()
    for step in range(1, args.max_iters + 1):
        try:
            xb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            xb, yb = next(train_iter)

        xb, yb = xb.to(device), yb.to(device)
        _, loss = model(xb, yb)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.max_iters:
            val_loss = evaluate(model, val_loader, device)
            row = {"step": step, "train_loss": float(loss.item()), "val_loss": float(val_loss)}
            log_rows.append(row)
            print(f"step {step:4d} | train loss {row['train_loss']:.4f} | val loss {row['val_loss']:.4f}")

    tokenizer.save(out_dir / "tokenizer.json")
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": asdict(config),
        "tokenizer_path": str(out_dir / "tokenizer.json"),
    }
    torch.save(checkpoint, checkpoint_dir / "tinygpt_finance.pt")

    with (out_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(log_rows)

    make_plot(log_rows, out_dir / "loss_curve.png")

    prompt = args.sample_prompt
    # Encode only characters that exist in the training vocabulary.
    prompt = "".join(ch for ch in prompt if ch in tokenizer.stoi)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = model.generate(idx, max_new_tokens=args.sample_tokens, temperature=0.8, top_k=30)
    sample_text = tokenizer.decode(generated[0].tolist())
    (out_dir / "sample_after_training.txt").write_text(sample_text, encoding="utf-8")

    summary = {
        "dataset": str(data_path),
        "num_characters": len(text),
        "vocab_size": tokenizer.vocab_size,
        "device": str(device),
        "final_train_loss": log_rows[-1]["train_loss"],
        "final_val_loss": log_rows[-1]["val_loss"],
        "sample_file": str(out_dir / "sample_after_training.txt"),
        "checkpoint": str(checkpoint_dir / "tinygpt_finance.pt"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved results:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
