#!/usr/bin/env python3
"""Train nawa on a text corpus.

    python scripts/train.py                     # defaults from config.py
    python scripts/train.py --steps 3000        # quick run
    python scripts/train.py --resume checkpoints/last.pt
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from config import Config
from nawa.dataset import Dataset, tokenize_corpus
from nawa.model import GPT
from nawa.tokenizer import Tokenizer
from nawa.trainer import train


def main() -> int:
    cfg = Config()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--steps", type=int, help="stop after N steps (overrides --epochs)")
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--resume", type=Path, help="continue from a checkpoint")
    parser.add_argument("--out", type=Path, default=cfg.train.checkpoint_dir)
    parser.add_argument("--retokenize", action="store_true")
    args = parser.parse_args()

    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "device": args.device,
        "max_steps": args.steps,
    }
    train_cfg = replace(cfg.train, **{k: v for k, v in overrides.items() if v is not None})
    torch.manual_seed(train_cfg.seed)
    torch.set_num_threads(train_cfg.num_threads)

    data_cfg = cfg.data
    if args.retokenize or not data_cfg.tokens_path.exists() or not data_cfg.tokenizer_path.exists():
        print(f"tokenizing {data_cfg.text_path} ...")
        tokenizer, n_tokens = tokenize_corpus(
            data_cfg.text_path, data_cfg.tokenizer_path, data_cfg.tokens_path, data_cfg.special
        )
        print(f"{n_tokens:,} tokens -> {data_cfg.tokens_path}")
    else:
        tokenizer = Tokenizer.load(data_cfg.tokenizer_path)

    data = Dataset(data_cfg.tokens_path, data_cfg.val_fraction)
    model = GPT(tokenizer.vocab_size, **asdict(cfg.model))
    best = train(
        model, data, cfg.model, train_cfg, args.out, data_cfg.tokenizer_path, resume=args.resume
    )
    print(f"done. best val loss {best:.3f}; checkpoints in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
