from __future__ import annotations

import argparse
from pathlib import Path


PARAGRAPHS = [
    "financial engineering studies risk return portfolio option hedge and price. a model reads past tokens and predicts the next token.",
    "a gpt style model is a decoder only transformer. it uses token embedding position embedding masked self attention and feed forward layers.",
    "masked self attention allows each token to attend only to previous tokens. this prevents the model from seeing the future answer.",
    "training reduces cross entropy loss. when the loss goes down the model assigns higher probability to the correct next character.",
    "this dataset is not tiny shakespeare. it is a small finance and artificial intelligence corpus prepared for a github repository.",
    "the result section reports training loss validation loss a loss curve a checkpoint and generated text from the trained model.",
    "multi head attention learns several views of the same sequence. residual connection and layer normalization make training more stable.",
    "the goal is educational. the model is tiny but the code shows the main idea behind gpt style language modeling in pytorch.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a small non-Shakespeare text dataset.")
    parser.add_argument("--out", type=str, default="data/finance_corpus.txt")
    parser.add_argument("--repeat", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(PARAGRAPHS * args.repeat)
    out.write_text(text, encoding="utf-8")
    print(f"Saved {out} ({len(text)} characters).")


if __name__ == "__main__":
    main()
