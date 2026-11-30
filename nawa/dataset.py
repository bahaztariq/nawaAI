"""Corpus -> one flat token file -> random training windows.

Tokenizing 19 MB of text on every run would be wasteful, so it happens once and
the ids are stored in a ``.bin`` file. A ``np.memmap`` then reads windows without
loading the whole thing into RAM, and random offsets give us batches.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .tokenizer import SPECIAL, Tokenizer

# The character vocabulary is tiny (~100), so uint16 is plenty and halves the
# file size versus int32. Widen this if you ever train on a BPE vocabulary >65k.
DTYPE = np.uint16


def tokenize_corpus(text_path, tokenizer_path, tokens_path, special: str | None = SPECIAL):
    """Encode the whole corpus once. Returns ``(tokenizer, token_count)``."""
    tok = Tokenizer.from_file(text_path, special=special)
    tok.save(tokenizer_path)
    ids = tok.encode(Path(text_path).read_text(encoding="utf-8")).astype(DTYPE)
    ids.tofile(tokens_path)
    return tok, len(ids)


class Dataset:
    """A memmapped token stream split into train/val at a document boundary."""

    def __init__(self, tokens_path, val_fraction: float = 0.1, special_id: int = 0, dtype=DTYPE):
        self.tokens = np.memmap(tokens_path, dtype=dtype, mode="r")
        # Never split a story in half: start the validation set at the first
        # document boundary after (1 - val_fraction) of the corpus.
        target = int(len(self.tokens) * (1 - val_fraction))
        starts = np.flatnonzero(self.tokens == special_id) + 1
        self.split = int(starts[np.searchsorted(starts, target)]) if len(starts) else target
        self.train = self.tokens[: self.split]
        self.val = self.tokens[self.split :]

    def get_batch(self, split: str, batch_size: int, block_size: int, device="cpu"):
        """Return (x, y) where y is x shifted one token to the left."""
        data = self.train if split == "train" else self.val
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)
