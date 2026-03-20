"""
FinetuneDataset

Reads the binary token + mask files produced by prepare.py and
serves (input, target, mask) triples to the trainer.

- input:  token ids [0 .. seq_len-1]
- target: token ids [1 .. seq_len]       (next-token prediction)
- mask:   float 1.0 on completion tokens, 0.0 on prompt tokens

Loss is computed as: mean(cross_entropy(input, target) * mask)
so gradients only flow through completion tokens.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class FinetuneDataset(Dataset):

    def __init__(self, data_dir: Path, split_name: str, seq_len: int):
        """
        Parameters
        ----------
        data_dir   : cfg.data_dir  (runs/<name>/data/)
        split_name : "train" or "validation"
        seq_len    : model max_seq_len from model config
        """
        self.seq_len = seq_len

        tok_path  = data_dir / f"{split_name}.bin"
        mask_path = data_dir / f"{split_name}_mask.bin"

        if not tok_path.exists():
            raise FileNotFoundError(
                f"Token file not found: {tok_path}\n"
                "Run scripts/prepare.py first."
            )

        self.tokens = np.memmap(tok_path,  dtype=np.uint16, mode="r")
        self.masks  = np.memmap(mask_path, dtype=np.uint16, mode="r")

        # number of full windows available
        # -1 because we need one extra token for the target shift
        self.num_sequences = max(0, len(self.tokens) // seq_len - 1)

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        end   = start + self.seq_len + 1    # +1 for target shift

        tokens = self.tokens[start:end].astype(np.int64)
        masks  = self.masks[start:end].astype(np.float32)

        x    = torch.from_numpy(tokens[:-1])          # input
        y    = torch.from_numpy(tokens[1:])            # target
        mask = torch.from_numpy(masks[1:])             # mask aligns with target

        return x, y, mask