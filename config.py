"""All hyperparameters in one place. Edit this file, not the training code.

Defaults are sized for CPU-only training on a laptop: ~0.8M parameters,
a 128-token context, and roughly one hour for one epoch over 19 MB of
TinyStories (the exact speed depends on the machine and its load).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"


@dataclass(frozen=True)
class DataConfig:
    text_path: Path = DATA_DIR / "tinystories.txt"
    tokens_path: Path = DATA_DIR / "tinystories.bin"
    tokenizer_path: Path = CHECKPOINT_DIR / "tokenizer.json"
    special: str = "<|endoftext|>"
    val_fraction: float = 0.10


@dataclass(frozen=True)
class ModelConfig:
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.05
    bias: bool = False
    tie_weights: bool = True


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    epochs: float = 1.0
    max_steps: int | None = None  # set to override epochs
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 20
    log_every: int = 25
    seed: int = 1337
    num_threads: int = 8
    device: str = "cpu"
    checkpoint_dir: Path = CHECKPOINT_DIR


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


if __name__ == "__main__":
    import pprint

    pprint.pprint(Config())
