from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Small GPT-style decoder-only Transformer configuration."""

    vocab_size: int
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1
