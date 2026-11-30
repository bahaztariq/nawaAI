"""Load a checkpoint and sample text from a prompt."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import GPT
from .tokenizer import Tokenizer


def load_model(path, device="cpu"):
    """Return ``(model, checkpoint)``. The checkpoint also carries the tokenizer path."""
    ckpt = torch.load(path, map_location=device)
    model = GPT(ckpt["vocab_size"], **ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.eval().to(device), ckpt


def load_tokenizer(ckpt, checkpoint_path):
    """Find the vocabulary next to a checkpoint.

    Checkpoints may store an absolute path from the machine that trained them
    (e.g. ``/home/me/project/checkpoints/tokenizer.json``). That path is wrong
    inside a container or after moving the project, so fall back to the
    ``tokenizer.json`` sitting beside the checkpoint, then to ``checkpoints/``.
    """
    stored = ckpt.get("tokenizer")
    candidates = [Path(stored)] if stored else []
    candidates += [
        Path(checkpoint_path).parent / "tokenizer.json",
        Path("checkpoints") / "tokenizer.json",
    ]
    for path in candidates:
        if path.exists():
            return Tokenizer.load(path)
    raise FileNotFoundError(f"tokenizer.json not found near {checkpoint_path}")


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
    device="cpu",
    stop_at_eos: bool = True,
) -> str:
    """Sample a continuation; the returned string includes the prompt.

    ``<|endoftext|>`` is a document boundary, not text. When ``stop_at_eos`` is
    true the model stops there and the marker is dropped from the output.
    """
    prompt_ids = tokenizer.encode(prompt)
    eos = tokenizer.stoi.get(tokenizer.special) if stop_at_eos and tokenizer.special else None
    seeded = len(prompt_ids) == 0
    ids = np.array([eos or 0], dtype=tokenizer.dtype) if seeded else prompt_ids

    # A single sequence does not benefit from multi-threading; on CPU the
    # synchronization overhead is much larger than the matmuls.
    torch.set_num_threads(1)
    x = torch.as_tensor(ids, dtype=torch.long, device=device)[None]
    out = model.generate(x, max_new_tokens, temperature, top_k, eos_id=eos)
    out_ids = out[0].tolist()

    if eos is not None:
        start = 1 if seeded else len(prompt_ids)
        end = next((i for i in range(start, len(out_ids)) if out_ids[i] == eos), len(out_ids))
        out_ids = out_ids[start:end] if seeded else out_ids[:end]

    return tokenizer.decode(out_ids)
