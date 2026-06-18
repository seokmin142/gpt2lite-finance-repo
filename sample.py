from __future__ import annotations

import argparse
from pathlib import Path

import torch

from gpt2lite import CharTokenizer, GPTConfig, TinyGPT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained TinyGPT checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/tinygpt_finance.pt")
    parser.add_argument("--tokenizer", type=str, default="results/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="In finance,")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    tokenizer = CharTokenizer.load(args.tokenizer)
    config = GPTConfig(**checkpoint["config"])

    model = TinyGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = "".join(ch for ch in args.prompt if ch in tokenizer.stoi)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
