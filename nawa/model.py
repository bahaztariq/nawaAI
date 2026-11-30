"""A minimal GPT: causal self-attention + MLP, trained to predict the next token.

That is the whole model. No library magic, no config soup — about 90 lines of
PyTorch that you can read top to bottom:

    token + position embeddings
        -> N x [LayerNorm -> attention -> residual, LayerNorm -> MLP -> residual]
        -> LayerNorm -> linear head -> logits over the vocabulary
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Multi-head causal self-attention.

    Every token builds a query, a key and a value. A token may only attend to
    itself and to tokens before it (the causal mask), which is what makes the
    model usable for next-token prediction.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float, bias: bool):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("mask", mask[None, None], persistent=False)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        if T > 1:
            # Queries are the last T positions; keys can include a longer cache.
            L = k.size(2)
            att = att.masked_fill(~self.mask[:, :, L - T : L, :L], float("-inf"))
        y = self.drop(att.softmax(dim=-1)) @ v
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C)), new_cache


class Block(nn.Module):
    """Pre-norm transformer block: attention, then a 4x wider feed-forward MLP."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float, bias: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = Attention(n_embd, n_head, block_size, dropout, bias)
        self.ln2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=bias),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x, cache=None):
        attn, new_cache = self.attn(self.ln1(x), cache)
        x = x + attn
        return x + self.mlp(self.ln2(x)), new_cache


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 4,
        n_head: int = 4,
        n_embd: int = 128,
        dropout: float = 0.05,
        bias: bool = False,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout, bias) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd, bias=bias)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        if tie_weights:
            self.head.weight = self.tok_emb.weight  # same matrix, fewer parameters

        self.apply(self._init_weights)
        # GPT-2 style: shrink residual projections by 1/sqrt(2 * n_layer).
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "mlp.2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (B, T) token ids. Returns logits (B, T, vocab) and optional loss."""
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x, _ = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.reshape(-1))
        return logits, loss

    def forward_cached(self, idx, caches):
        """Forward pass that reuses keys/values from previous tokens.

        Only the new tokens in ``idx`` are embedded and pushed through the
        blocks; attention reads the cached keys/values. This makes each
        generation step O(1) in context length instead of O(T).
        """
        T = idx.shape[1]
        start = caches[0][0].size(2) if caches[0] is not None else 0
        pos = torch.arange(start, start + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        new_caches = []
        for block, cache in zip(self.blocks, caches):
            x, new_cache = block(x, cache)
            new_caches.append(new_cache)
        x = self.ln_f(x)
        return self.head(x), new_caches

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_id: int | None = None,
    ):
        """Autoregressively append tokens to idx (B, T) and return the result.

        If ``eos_id`` is set, generation stops as soon as every sequence emits it.
        """
        idx = idx[:, -self.block_size :]
        caches = [None] * len(self.blocks)
        logits, caches = self.forward_cached(idx, caches)
        for step in range(max_new_tokens):
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_ids = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_ids], dim=1)
            if eos_id is not None and bool((next_ids == eos_id).all()):
                break
            if step + 1 < max_new_tokens:
                if caches[0][0].size(2) < self.block_size:
                    logits, caches = self.forward_cached(next_ids, caches)
                else:
                    # Absolute position embeddings cannot slide token by token,
                    # so re-encode a shorter window and leave room to continue.
                    context = idx[:, -(self.block_size * 3 // 4) :]
                    caches = [None] * len(self.blocks)
                    logits, caches = self.forward_cached(context, caches)
        return idx
