"""Character-level tokenizer: text <-> integer IDs.

A model only ever sees integers. The tokenizer owns the mapping, so it must be
saved next to every checkpoint: weights trained on vocabulary A are meaningless
with vocabulary B.

Design notes
------------
* The vocabulary is sorted, so it is deterministic across runs and machines.
* ``<|endoftext|>`` is a *special* token: it occupies id 0 and is matched as a
  whole string, never character by character. That is what lets a model learn
  "a document ended here" in one position instead of thirteen.
* ``encode`` returns a numpy array, not a list. A 19 MB corpus is ~19M ids; as
  Python ints that is several hundred MB, as ``uint8`` it is 19 MB.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPECIAL = "<|endoftext|>"
SPECIAL_ID = 0


def _dtype_for(vocab_size: int):
    """Smallest unsigned dtype that can hold every id."""
    if vocab_size <= 256:
        return np.uint8
    if vocab_size <= 65_536:
        return np.uint16
    return np.uint32


class Tokenizer:
    """Maps characters to ids and back, with optional special tokens."""

    def __init__(self, vocab: list[str], special: str | None = SPECIAL):
        if not vocab:
            raise ValueError("vocabulary must not be empty")
        if special is not None:
            if special not in vocab:
                raise ValueError(f"special token {special!r} is missing from the vocabulary")
            if vocab.index(special) != SPECIAL_ID:
                raise ValueError(f"special token must sit at id {SPECIAL_ID}")

        self.vocab = list(vocab)
        self.special = special
        self.itos = list(vocab)
        self.stoi = {token: i for i, token in enumerate(vocab)}
        self.dtype = _dtype_for(len(vocab))

    # -- construction -------------------------------------------------------

    @classmethod
    def from_text(cls, text: str, special: str | None = SPECIAL) -> "Tokenizer":
        """Build a character vocabulary from a corpus.

        Occurrences of ``special`` are removed before collecting characters, so
        the marker's own characters only enter the vocabulary if they also occur
        in ordinary text.
        """
        body = text.replace(special, "") if special else text
        chars = sorted(set(body))
        vocab = ([special] if special else []) + chars
        return cls(vocab, special=special)

    @classmethod
    def from_file(cls, path: str | Path, special: str | None = SPECIAL) -> "Tokenizer":
        return cls.from_text(Path(path).read_text(encoding="utf-8"), special=special)

    # -- core API -----------------------------------------------------------

    def encode(self, text: str) -> np.ndarray:
        """Turn text into an array of ids.

        Raises ``ValueError`` naming the offending character if the text contains
        something the vocabulary has never seen. Silently mapping unknowns to a
        placeholder hides bugs; at this scale an explicit error is better.
        """
        if self.special and self.special in text:
            parts = text.split(self.special)
            pieces = []
            for i, part in enumerate(parts):
                if i:
                    pieces.append(np.array([SPECIAL_ID], dtype=self.dtype))
                pieces.append(self._encode_chars(part))
            return np.concatenate(pieces) if pieces else np.empty(0, dtype=self.dtype)
        return self._encode_chars(text)

    def _encode_chars(self, text: str) -> np.ndarray:
        stoi = self.stoi
        try:
            return np.fromiter((stoi[c] for c in text), dtype=self.dtype, count=len(text))
        except KeyError as exc:
            bad = exc.args[0]
            raise ValueError(
                f"character {bad!r} (U+{ord(bad):04X}) is not in the vocabulary; "
                f"rebuild the tokenizer on a corpus that contains it"
            ) from None

    def decode(self, ids) -> str:
        """Turn ids back into text. Accepts lists, numpy arrays or tensors."""
        itos = self.itos
        return "".join(itos[int(i)] for i in ids)

    # -- persistence --------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, path: str | Path) -> None:
        payload = {"type": "char", "special": self.special, "vocab": self.vocab}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["vocab"], special=payload.get("special"))

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        special = f", special={self.special!r}" if self.special else ""
        return f"Tokenizer(vocab_size={self.vocab_size}, dtype={self.dtype.__name__}{special})"
