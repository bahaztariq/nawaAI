"""Training loop: AdamW + cosine schedule, periodic evaluation, checkpoints."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .model import GPT


def lr_at(step: int, cfg, total: int) -> float:
    """Linear warmup, then cosine decay down to ``lr * min_lr_ratio``."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


@torch.no_grad()
def estimate_loss(model: GPT, data, cfg, device) -> dict[str, float]:
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(cfg.eval_batches)
        for i in range(cfg.eval_batches):
            x, y = data.get_batch(split, cfg.batch_size, model.block_size, device)
            losses[i] = model(x, y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(path: Path, model: GPT, model_cfg, step: int, val_loss: float, **extra):
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(model_cfg),
            "vocab_size": model.vocab_size,
            "step": step,
            "val_loss": val_loss,
            **extra,
        },
        path,
    )


def train(model, data, model_cfg, cfg, out_dir, tokenizer_path, resume=None, log=print):
    """Train ``model`` and write ``last.pt`` / ``best.pt`` to ``out_dir``.

    Returns the best validation loss seen during this run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    model.to(device).train()

    tokens_per_step = cfg.batch_size * model.block_size
    total = cfg.max_steps or max(1, int(cfg.epochs * len(data.train) / tokens_per_step))
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay
    )

    start, best = 0, float("inf")
    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        start = ckpt["step"]
        best = ckpt.get("best", ckpt.get("val_loss", best))
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])

    log(f"params   {model.num_params():,}")
    log(f"steps    {start} -> {total} ({tokens_per_step:,} tokens/step)")
    log(f"device   {device}")

    started = time.time()
    for step in range(start, total):
        lr = lr_at(step, cfg, total)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y = data.get_batch("train", cfg.batch_size, model.block_size, device)
        _, loss = model(x, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step % cfg.log_every == 0:
            elapsed = time.time() - started
            log(f"step {step:6d}/{total} | loss {loss.item():.3f} | lr {lr:.2e} | {elapsed:.0f}s")

        if (step + 1) % cfg.eval_interval == 0 or step + 1 == total:
            losses = estimate_loss(model, data, cfg, device)
            log(f"eval {step + 1:6d} | train {losses['train']:.3f} | val {losses['val']:.3f}")
            common = {"tokenizer": str(tokenizer_path), "optimizer": opt.state_dict()}
            save_checkpoint(out_dir / "last.pt", model, model_cfg, step + 1, losses["val"],
                            best=min(best, losses["val"]), **common)
            if losses["val"] < best:
                best = losses["val"]
                save_checkpoint(out_dir / "best.pt", model, model_cfg, step + 1, best,
                                tokenizer=str(tokenizer_path))

    return best
