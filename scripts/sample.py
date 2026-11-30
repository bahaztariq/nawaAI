#!/usr/bin/env python3
"""Generate a story from a trained checkpoint.

    python scripts/sample.py --prompt "Once upon a time"
    python scripts/sample.py --prompt "The little dog" --temperature 0.7 --top-k 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config
from nawa.generate import generate_text, load_model, load_tokenizer


def main() -> int:
    cfg = Config()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=cfg.train.checkpoint_dir / "best.pt")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--no-stop-at-eos", action="store_false", dest="stop_at_eos",
                        help="keep generating past <|endoftext|> instead of stopping")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model, ckpt = load_model(args.checkpoint, args.device)
    tokenizer = load_tokenizer(ckpt, args.checkpoint)
    print(generate_text(
        model,
        tokenizer,
        args.prompt,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.device,
        stop_at_eos=args.stop_at_eos,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
