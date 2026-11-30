# nawa

**A tiny language model that writes children's stories — built from scratch, trained on a CPU, and small enough to read in one sitting.**

nawa is a ~0.8M-parameter GPT trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). It is not a chatbot and not an assistant. It is a complete, honest language-model pipeline in about 700 lines of Python: character tokenizer → data loader → transformer → training loop → sampler → tiny web UI.

Everything here runs on a laptop with no GPU.

```text
Once upon a time, there was a little girl named Lily. She was so excited to climb
her mommy and said it was too share and her mommy was happy. As they said, "Hello,"
```

---

## Contents

1. [What you get](#what-you-get)
2. [Quick start](#quick-start)
3. [Docker](#docker)
4. [Results](#results)
5. [How it works](#how-it-works)
6. [Project layout](#project-layout)
7. [Configuration](#configuration)
8. [Command reference](#command-reference)
9. [Chat UI and API](#chat-ui-and-api)
10. [Training guide](#training-guide)
11. [Make it your own](#make-it-your-own)
12. [Troubleshooting](#troubleshooting)
13. [Limits](#limits)
14. [Credits](#credits)

---

## What you get

| Piece | What it is |
|---|---|
| `nawa/tokenizer.py` | Character-level tokenizer with a special `<|endoftext|>` document token |
| `nawa/dataset.py` | Tokenizes the corpus once into a `.bin` file, memmaps it, samples `(x, y)` batches |
| `nawa/model.py` | GPT: causal self-attention, MLP blocks, tied embeddings, sampling |
| `nawa/trainer.py` | AdamW + warmup/cosine LR, evaluation, `best.pt` / `last.pt` checkpoints |
| `nawa/generate.py` | Load a checkpoint and continue a prompt |
| `scripts/` | `prepare_data.py`, `train.py`, `sample.py` |
| `api/main.py` | FastAPI server with `/chat` and `/health` |
| `web/index.html` | Single-file chat UI (no build step) |
| `config.py` | Every hyperparameter in one place |

No frameworks beyond PyTorch. No Hugging Face `transformers`, no tokenizers library, no training loop library. The model is written directly against `torch.nn`.

---

## Quick start

Requirements: Python 3.12+, ~1 GB of free disk for the corpus, and patience (training is CPU-bound).

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download TinyStories (19 MB, already checksum-verified)
python scripts/prepare_data.py

# 3. Train (~1 hour on a 12th-gen i5; see Training guide)
python scripts/train.py

# 4. Generate from the terminal
python scripts/sample.py --prompt "Once upon a time"

# 5. Or chat in the browser
uvicorn api.main:app --reload
# open http://127.0.0.1:8000
```

Training writes three files to `checkpoints/`:

- `tokenizer.json` — the vocabulary; useless to swap after training
- `best.pt` — lowest validation loss
- `last.pt` — most recent step, with optimizer state, for `--resume`

If you just want to see the pipeline work, train for 100 steps first:

```bash
python scripts/train.py --steps 100 --out checkpoints/smoke
python scripts/sample.py --checkpoint checkpoints/smoke/best.pt --max-new-tokens 60
```

The output will be gibberish — 100 steps is only a pipeline test. That is expected.

---

## Docker

The image contains Python, PyTorch, and the code. `data/` and `checkpoints/` are bind-mounted from the host, so training and serving share files and you never rebuild the image to change a checkpoint.

```bash
# Build once
docker compose build

# Serve the chat UI at http://127.0.0.1:8000
# (requires checkpoints/best.pt or last.pt on the host)
docker compose up -d

# Download the corpus (only if data/tinystories.txt is missing)
docker compose run --rm train python scripts/prepare_data.py

# Train from scratch, or continue from a checkpoint
docker compose run --rm train python scripts/train.py
docker compose run --rm train python scripts/train.py --resume checkpoints/last.pt --epochs 2

# Sample in the terminal
docker compose run --rm train python scripts/sample.py --prompt "Once upon a time"

# Stop the web server
docker compose down
```

Notes:

- `docker compose up` starts only `web`. The `train` service is behind the `train` profile so it does not start by accident.
- Containers run as UID/GID 1000 by default, so files written to the mounts stay owned by your host user. If your UID differs, prefix commands with `NAWA_UID=$(id -u) NAWA_GID=$(id -g)`.
- The corpus and checkpoints are **not** baked into the image (see `.dockerignore`). Mount them, or copy them in with `docker cp`.
- Without a checkpoint, the server still starts and `/health` returns `{"ok": false}`; `/chat` returns 503.
- Plain Docker works too: `docker run --rm -p 8000:8000 -v "$PWD/checkpoints:/app/checkpoints" nawa:latest`.

---

## Results

Defaults in `config.py`, one epoch over the 19 MB TinyStories validation split.

| | |
|---|---|
| Parameters | **816,384** |
| Layers / heads / width | 4 / 4 / 128 |
| Context length | 128 characters |
| Vocabulary | 97 (96 characters + `<|endoftext|>`) |
| Training tokens | 19,169,111 (17.25M train / 1.92M validation) |
| Batch size | 32 sequences × 128 tokens = 4,096 tokens/step |
| Steps per epoch | 4,212 |
| Optimizer | AdamW, lr 1e-3, warmup 100, cosine decay |
| Final loss | **1.004** train / **1.027** validation (best) |
| Training time | **54 minutes**, CPU-only (8 threads, 3,210 s) |

Loss is cross-entropy per character in nats. Random guessing over 97 symbols is `ln(97) ≈ 4.57`; the model starts near 4.6 and ends near 1.0. Perplexity is `e^loss`, so ~2.8 possible next characters on average.

### Sample output

```bash
python scripts/sample.py --prompt "Once upon a time" --temperature 0.65 --top-k 25
```

```text
Once upon a time, there was a little boy named Timmy. Timmy loved to play with
her kind and he was stopped on the big red beautiful and found a new nice by and
kept i
```

```bash
python scripts/sample.py --prompt "One day, Lily" --temperature 0.6 --top-k 20
```

```text
One day, Lily was playing with his friends like in the floor. They had a lot of
fun tjucket.
<|endoftext|>

Once upon a time, there was a little girl named Lily. She liked to play with her
friends. They looked at the bear and
```

`<|endoftext|>` is the document boundary the model learned; after emitting it, the
model starts a fresh story. Occasional misspellings (`tjucket`) are expected at
this size — see [Limits](#limits).

Generation is sampled, so every run differs. Temperature and `top_k` are the two knobs that matter; see [Generation](#generation).

---

## How it works

The whole system is one idea repeated: **predict the next character, then append it and predict again.**

```text
text ──► tokenizer ──► ids ──► dataset ──► (x, y) batches
                                             │
                                             ▼
                                   GPT forward pass
                                             │
                                   logits + cross-entropy
                                             │
                                    AdamW update
                                             │
                                             ▼
prompt ──► GPT.generate ──► new ids ──► tokenizer ──► story
```

### Tokenizer

`nawa/tokenizer.py` maps each character to an integer. For TinyStories that is 96 distinct characters plus one special token, `<|endoftext|>`, which marks a document boundary. The special token is matched as a whole string, so "story ended" costs one position instead of thirteen.

Why characters instead of words or BPE?

- **Zero unknowns.** Any English text can be encoded; there is no `<unk>` token.
- **Tiny vocabulary.** 97 output classes instead of 32,000 — a small model can actually learn them from 19 MB.
- **Simple.** No merge rules, no vocabulary training, no library.

The trade-off is sequence length: a 128-token context is only about 128 characters, roughly two sentences. A BPE tokenizer would fit 3–4× more text in the same context. See [Make it your own](#make-it-your-own).

```python
from nawa.tokenizer import Tokenizer

tok = Tokenizer.from_file("data/tinystories.txt")
ids = tok.encode("Once upon a time")   # numpy uint8 array
tok.decode(ids)                        # "Once upon a time"
tok.save("checkpoints/tokenizer.json")
```

Unknown characters raise a `ValueError` naming the character. That is deliberate: silently mapping them to a placeholder hides bugs. Emoji and most non-Latin scripts are **not** in this vocabulary.

### Dataset

`nawa/dataset.py` does three things:

1. **Tokenize once.** `tokenize_corpus()` reads the text, encodes it, and writes `data/tinystories.bin` (uint16). Tokenizing 19 MB takes a few seconds; doing it every run would be wasteful.
2. **Split by document.** The validation set starts at the first `<|endoftext|>` after 90% of the corpus. A story is never half in train and half in validation — otherwise validation loss is a lie.
3. **Sample windows.** A batch is 32 random offsets into the memmapped array. `x` is `tokens[i : i+128]`; `y` is the same window shifted one character left. The model is always asked: *given these 128 characters, what comes next at every position?*

The memmap means the 38 MB token file never has to be fully loaded. On a bigger corpus this matters a lot.

### Model

`nawa/model.py` is a standard decoder-only transformer, pre-norm, no biases.

```text
idx (B, T)
  ├─ token embedding        (vocab, 128)
  ├─ position embedding     (128, 128)
  └─ dropout
        │
        ▼  4 × Block
  ┌─────────────────────────────────────────┐
  │ x = x + Attention(LayerNorm(x))         │
  │ x = x + MLP(LayerNorm(x))               │
  └─────────────────────────────────────────┘
        │
  LayerNorm → Linear(128 → vocab) → logits (B, T, vocab)
```

**Causal self-attention.** Each token projects to a query `q`, key `k`, and value `v`. Attention weights are

```text
softmax( q · kᵀ / √d  +  mask )
```

where the mask is `0` for positions `≤ t` and `-∞` for positions `> t`. The `-∞` becomes zero after softmax, so a token can never see the future. That single constraint is what turns a generic sequence model into a language model.

**Why 4 heads?** Each head attends to a different relationship (previous word, matching quote, repeated name). Four heads of width 32 are enough at this scale.

**Weight tying.** The output projection reuses the token embedding matrix (`head.weight = tok_emb.weight`). This saves parameters and tends to help small models: the same vector means "the character `a`" on input and output.

**Parameter count.** Roughly `12 · n_layer · n_embd² + vocab · n_embd`. For 4/128/97 that is ~816k.

The model's `forward` returns both logits and, when targets are given, the cross-entropy loss. `generate` is a loop over `forward` with sampling.

### Training

`nawa/trainer.py`:

1. Compute the step budget from the actual token count: `epochs · train_tokens / (batch_size · block_size)`.
2. AdamW with `betas=(0.9, 0.95)`, weight decay 0.1.
3. Linear warmup for 100 steps, then cosine decay to 10% of the peak LR.
4. Clip gradients to norm 1.0.
5. Every 250 steps, average the loss over 20 batches of train and validation.
6. Write `last.pt` every evaluation; write `best.pt` when validation loss improves.

A step is one forward pass, one backward pass, one optimizer update. Because `y` is `x` shifted by one, a single forward pass produces 128 independent next-character predictions — that is why the loss is computed over `B · T` positions at once.

`last.pt` also stores the optimizer state, so `--resume` continues with momentum intact rather than restarting it.

### Generation

`GPT.generate` is a sampling loop with a **KV cache**:

```python
run the prompt through the model once, keeping every layer's keys and values
for each new token:
    reuse the cached keys/values; push only the new token through the blocks
    keep only the top_k logits
    sample one token from softmax(logits)
    append it and cache its key/value
```

- **Temperature** `< 1` sharpens the distribution (safer, more repetitive); `> 1` flattens it (more surprising, more errors). `0.7`–`0.8` is a good range.
- **Top-k** throws away all but the `k` most likely characters before sampling, which prevents rare catastrophic choices. `40` of 97 is reasonable; `0` disables it.
- **EOS** — when the model emits `<|endoftext|>`, generation stops and the marker is removed from the text. `--no-stop-at-eos` keeps going instead.

The cache makes each step cost about one token instead of the whole context. Because this model uses learned *absolute* position embeddings, the context cannot slide one token at a time without re-encoding; every 32 generated tokens it re-encodes the last 96-token window and continues. A 250–300 character story takes a few seconds on CPU.

Single-sequence decoding is faster on **one thread** than on many: the model is tiny, and thread synchronization costs more than the matmuls. `generate_text` sets `torch.set_num_threads(1)` for that reason. Training still uses 8 threads.

---

## Project layout

```text
nawaAI/
├── config.py               # all hyperparameters
├── requirements.txt
├── Dockerfile              # CPU image: Python + PyTorch + code
├── docker-compose.yaml     # web + train services, bind-mounted data/checkpoints
├── docker-compose.override.yaml  # local-only: publishes port 8000
├── .dockerignore
├── README.md               # this guide
├── GUIDE.md                # original scaffold curriculum (background reading)
│
├── nawa/
│   ├── tokenizer.py        # text ↔ ids
│   ├── dataset.py          # tokenize once, memmap, batches
│   ├── model.py            # attention, block, GPT, generate
│   ├── trainer.py          # loss, schedule, checkpoints
│   └── generate.py         # load checkpoint, sample text
│
├── scripts/
│   ├── prepare_data.py     # download + verify a corpus
│   ├── train.py            # CLI trainer
│   └── sample.py           # CLI sampler
│
├── api/main.py             # FastAPI app
├── web/index.html          # chat UI (inline CSS + JS)
├── tests/                  # tokenizer, model, dataset tests
│
├── data/                   # corpus + .bin tokens (gitignored)
└── checkpoints/            # tokenizer.json, best.pt, last.pt (gitignored)
```

---

## Configuration

Everything lives in `config.py`. Edit it, then rerun training. The CLI can override the training knobs without touching the file.

### Model

| Field | Default | Meaning |
|---|---|---|
| `block_size` | `128` | Context length in tokens (characters here) |
| `n_layer` | `4` | Transformer blocks |
| `n_head` | `4` | Attention heads (must divide `n_embd`) |
| `n_embd` | `128` | Embedding width |
| `dropout` | `0.05` | Applied to embeddings, attention, MLP |
| `bias` | `False` | Bias terms in linear layers and LayerNorm |
| `tie_weights` | `True` | Share input/output embedding matrix |

### Training

| Field | Default | Meaning |
|---|---|---|
| `batch_size` | `32` | Sequences per step |
| `lr` | `1e-3` | Peak learning rate |
| `min_lr_ratio` | `0.1` | Final LR as a fraction of peak |
| `warmup_steps` | `100` | Linear warmup |
| `epochs` | `1.0` | Passes over the training split |
| `max_steps` | `None` | Hard cap; overrides `epochs` |
| `weight_decay` | `0.1` | AdamW decoupled decay |
| `grad_clip` | `1.0` | Max gradient norm |
| `eval_interval` | `250` | Steps between evaluations |
| `eval_batches` | `20` | Batches averaged per evaluation |
| `log_every` | `25` | Steps between log lines |
| `seed` | `1337` | Torch RNG seed |
| `num_threads` | `8` | CPU threads |
| `device` | `"cpu"` | `cpu`, `cuda`, or `mps` |
| `checkpoint_dir` | `checkpoints/` | Output directory |

### Data

| Field | Default | Meaning |
|---|---|---|
| `text_path` | `data/tinystories.txt` | Raw corpus |
| `tokens_path` | `data/tinystories.bin` | Cached token ids |
| `tokenizer_path` | `checkpoints/tokenizer.json` | Vocabulary |
| `special` | `<|endoftext|>` | Document separator |
| `val_fraction` | `0.10` | Validation share |

---

## Command reference

### `scripts/prepare_data.py`

Downloads a corpus from the Hugging Face Hub, verifies its size and SHA-256, and writes `data/meta-<name>.json`.

```bash
python scripts/prepare_data.py                  # TinyStories, 19 MB
python scripts/prepare_data.py --list           # available corpora
python scripts/prepare_data.py --dataset tinyshakespeare
python scripts/prepare_data.py --dataset tinystories-train --max-bytes 100MB
python scripts/prepare_data.py --force          # re-download
```

### `scripts/train.py`

```bash
python scripts/train.py                         # config.py defaults
python scripts/train.py --steps 1000            # quick run
python scripts/train.py --epochs 3 --lr 5e-4    # longer, gentler
python scripts/train.py --batch-size 64
python scripts/train.py --device cuda
python scripts/train.py --resume checkpoints/last.pt
python scripts/train.py --out checkpoints/run2
python scripts/train.py --retokenize            # rebuild data/*.bin
```

`--steps` wins over `--epochs`. `--resume` restores model weights, step counter, and optimizer state; the step budget is still computed from `--epochs`/`--steps`.

### `scripts/sample.py`

```bash
python scripts/sample.py
python scripts/sample.py --prompt "The little dog"
python scripts/sample.py --prompt "Lily found a" --max-new-tokens 400
python scripts/sample.py --temperature 0.6 --top-k 20
python scripts/sample.py --checkpoint checkpoints/last.pt
```

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint` | `checkpoints/best.pt` | Weights to load |
| `--prompt` | `Once upon a time` | Starting text |
| `--max-new-tokens` | `250` | Characters to generate |
| `--temperature` | `0.8` | Sampling temperature |
| `--top-k` | `40` | Keep only the top k candidates |
| `--device` | `cpu` | `cpu`, `cuda`, or `mps` |

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers tokenizer round-trips, dataset splitting/shifting, output shapes, and the causal mask (future tokens must not affect past logits).

---

## Chat UI and API

Start the server:

```bash
uvicorn api.main:app --reload
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | `{"ok": true}` when a checkpoint is loaded |
| `POST` | `/chat` | Generate a continuation |
| `GET` | `/docs` | Interactive OpenAPI docs |

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Once upon a time", "max_new_tokens": 200, "temperature": 0.8, "top_k": 40}'
```

```json
{"text": "Once upon a time, there was a little cat..."}
```

The model loads once at startup from `checkpoints/best.pt` (falling back to `last.pt`). If neither exists, `/health` reports false and `/chat` returns HTTP 503 with a message telling you to train first. Generation is synchronous and runs in FastAPI's threadpool, so one slow request does not block the event loop.

The UI is one HTML file with inline CSS and JavaScript — no npm, no bundler. It has a prompt box, preset prompts, temperature and length sliders, and calls `POST /chat`.

---

## Training guide

### Time and memory

These are measurements from the machine this project was built on: 12th-gen Intel i5-1235U, 12 threads, 16 GB RAM, no GPU. Other machines will differ; the ratio between configs is more useful than the absolute numbers.

| Run | Steps | Tokens seen | Time (approx.) |
|---|---|---|---|
| Smoke test | 100 | 0.4M | ~1 min |
| Default | 4,212 | 17.3M (1 epoch) | ~54 min |
| Better | 12,600 | 51.6M (3 epochs) | ~3 hours |
| Overnight | 25,000 | 102M (6 epochs) | ~6 hours |

Peak RAM is dominated by the corpus memmap and PyTorch itself: well under 1 GB. Checkpoints are ~3 MB (`best.pt`) and ~9 MB (`last.pt`, includes optimizer state).

### CPU tuning

- `num_threads = 8` measured fastest on this 12-thread laptop. More threads can be slower due to contention; benchmark `4`, `8`, and `12` on your machine.
- Close browsers and IDEs while training. Throughput on a loaded machine can drop by 2–4×.
- Larger batches do not help this model much on CPU; 32 is a good balance.
- `block_size` trades context for speed. 128 is the sweet spot here; 256 doubles the attention cost per step but halves the number of steps for the same number of tokens.

### On a GPU

Change `device = "cuda"` in `config.py` (or pass `--device cuda`), and install a CUDA build of PyTorch. Then scale the model up — a 4-layer, 128-wide model will not come close to using a modern GPU. Try `n_layer=8`, `n_embd=384`, `n_head=6`, `block_size=256`, `batch_size=64`. Training drops from hours to minutes, and quality improves substantially.

### Reading the logs

```text
params   816,384
steps    0 -> 4211 (4,096 tokens/step)
step      0/4211 | loss 4.620 | lr 1.00e-05 | 1s
step     25/4211 | loss 3.180 | lr 2.50e-04 | 18s
eval    250 | train 2.040 | val 2.038
...
```

- **Loss starts near `ln(vocab_size)`.** For 97 characters that is 4.57. Much higher means an initialization or data bug.
- **Train and validation should fall together.** Validation rising while train falls is overfitting — use more data, more dropout, or fewer epochs.
- **Loss should fall fast at first.** If it plateaus above ~3, check the LR (too high can diverge, too low crawls) and confirm `y` is shifted correctly.
- **`lr` is printed** so you can see warmup and decay actually happen.

---

## Make it your own

### Train on your own text

1. Put a UTF-8 text file in `data/`, e.g. `data/mydata.txt`.
2. Point `DataConfig.text_path` and `tokens_path` at it in `config.py`.
3. Run `python scripts/train.py --retokenize`.

Keep documents separated by `<|endoftext|>` if your file is a collection of independent texts. The tokenizer is built from whatever characters appear, so the vocabulary adapts automatically.

### Make the model bigger

Edit `ModelConfig` and retrain:

| Preset | Layers | Width | Heads | Block | Params (approx.) |
|---|---|---|---|---|---|
| Tiny (default) | 4 | 128 | 4 | 128 | 0.8M |
| Small | 6 | 192 | 6 | 256 | 2.7M |
| Medium | 8 | 384 | 6 | 256 | 11M |
| Large | 12 | 768 | 12 | 512 | 85M |

The last two need a GPU. Rule of thumb: keep `n_embd / n_head` between 32 and 128, and `block_size` a power of two.

### Better tokenization

The biggest quality jump per line of code is replacing the character tokenizer with a small BPE vocabulary (1k–4k merges). That shortens sequences 3–4×, so a 128-token context covers a full story instead of two sentences. You would implement `train_bpe()` and change `Dataset` to store uint16 ids (it already does), plus widen the tokenizer dtype. Everything downstream — model, trainer, sampler — stays the same.

### Faster inference

`GPT.generate` already uses a KV cache, so each step is `O(1)` in context length instead of `O(T)`. Further speedups would come from batching several requests, int8/float16 quantization, or `torch.compile`. On a GPU the same code is dramatically faster without changes.

### Try other corpora

`scripts/prepare_data.py --list` shows TinyShakespeare and the full 1.9 GB TinyStories training split. TinyShakespeare is a good smoke test; the full split with `--max-bytes 100MB` is the natural next step after the 19 MB validation split.

---

## Troubleshooting

**`FileNotFoundError: data/tinystories.txt`** — run `python scripts/prepare_data.py` first.

**`503 no checkpoint loaded`** — `checkpoints/best.pt` is missing. Train, or point the API at an existing file.

**`ValueError: character '…' is not in the vocabulary`** — the prompt contains a character the corpus never saw (emoji, curly quotes, accents). Use plain ASCII or rebuild the tokenizer on text that contains it.

**Training is extremely slow** — check `uptime` / `top`. A browser or IDE competing for cores can cut throughput several-fold. Try `num_threads=4`, close other apps, and keep `block_size=128`.

**Loss stays near 4.6** — the model is not learning. Confirm `y` is `x` shifted by one (the dataset test checks this), that the LR is `1e-3` and warmup is running, and that the corpus actually tokenized (not an empty `.bin`).

**Loss goes to `nan`** — LR too high or a bad batch. Lower `lr` to `5e-4`, keep gradient clipping at 1.0, and restart.

**Out of memory** — this model should never do that. If it does, another process is holding RAM; lower `batch_size` to 16 and `eval_batches` to 5.

**`torch` install pulls gigabytes of CUDA packages** — you are on a machine without an NVIDIA GPU. `requirements.txt` already points at the CPU wheel index; keep that line.

**Generation repeats itself** — raise `temperature` slightly (0.9) or lower `top_k`; repetition is also a sign of too little training.

**Different results after retraining** — training is stochastic. `seed` fixes the RNG, but thread scheduling and library versions can still introduce small differences.

---

## Limits

Be honest about what 0.8M parameters and a 128-character context can do:

- It writes **short, simple children's stories** in the style of TinyStories. That is the entire training distribution.
- It does **not follow instructions**, answer questions, do math, or know facts. There is no chat template and no RLHF.
- It forgets everything before the last 128 characters. A prompt longer than that is truncated.
- Character-level output occasionally misspells words. This is a property of the tokenizer and the model size, not a bug.
- It has no safety layer. It can produce odd or inappropriate text; it is a research/learning artifact, not a product.

If you want a usable assistant, this is the wrong scale. If you want to understand every line of a working language model, it is exactly the right scale.

---

## Credits

- **Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li, licensed CDLA-Sharing-1.0.
- **Architecture:** *Attention Is All You Need* (Vaswani et al., 2017) and GPT-2 (Radford et al., 2019).
- **Pedagogy:** Andrej Karpathy's *Let's build GPT* and [nanoGPT](https://github.com/karpathy/nanoGPT), which this implementation deliberately echoes in miniature.
- `GUIDE.md` in this repo is the original scaffold curriculum and is kept for background reading.

The code in this repository is yours to use, modify, and learn from.
