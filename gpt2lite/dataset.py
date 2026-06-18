from __future__ import annotations

import torch
from torch.utils.data import Dataset


class NextTokenDataset(Dataset):
    """GPT-style next-token dataset.

    For a block size T:
        x = tokens[i : i + T]
        y = tokens[i + 1 : i + T + 1]

    The model predicts y at every position, not just one final character.
    """

    def __init__(self, token_ids: list[int] | torch.Tensor, block_size: int) -> None:
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = int(block_size)
        if len(self.data) <= self.block_size:
            raise ValueError("Dataset is too short for the selected block_size.")

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y
