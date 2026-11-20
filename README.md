# Pebble

**A tiny language model, built from scratch, served through a ChatGPT-like interface.**

Pebble is a personal learning project with two halves:

1. **The model** — a small GPT-style transformer implemented from first principles in PyTorch, trained on a text corpus you choose.
2. **The product** — a FastAPI backend that exposes the model over HTTP, plus a minimal browser chat UI that talks to that API.

Everything under `pebble/`, `api/`, `scripts/`, and `web/` is intentionally **empty**. This repository is a scaffold: the folders, dependency list, and this document are the design; you write the implementation yourself.

**New to this? Read [`GUIDE.md`](GUIDE.md) first.** It is a topic-by-topic curriculum covering the theory and the "how to do it" for every file in this project — from tokenization and attention to FastAPI and the chat UI — without giving you any finished code.

## Why "Pebble"

Small, solid, foundational. It is not trying to be a general-purpose assistant. It is a complete end-to-end system you understand line by line — tokenizer, attention, training loop, inference, API, UI — that runs on a CPU-only laptop.

## Hardware context

This project was scaffolded on a machine with:

- **No discrete GPU** — Intel UHD integrated graphics only (no CUDA)
- **CPU**: 12th-gen Intel Core i5-1235U, 10 cores / 12 threads
- **RAM**: 16 GB
- **Disk**: plenty

That means **CPU-only training**. Keep the model small (roughly 1M parameters, 4 layers, 128 embedding dim, 128-token context) and training takes tens of minutes rather than days. Scaling to hundreds of millions of parameters requires a GPU (Colab, or a rented instance), which is a later phase of the project.

## Architecture

```
Text corpus
    │
    ▼
[ Tokenizer ] ──► integer token IDs
    │
    ▼
[ Dataset / batching ] ──► (x, y) pairs, y = x shifted by one token
    │
    ▼
[ Pebble model ] ──► embeddings → transformer blocks → LM head → logits
    │
    ▼
[ Trainer ] ──► cross-entropy loss, AdamW, checkpoints
    │
    ▼
[ Inference / generation ] ──► sampled token sequence
    │
    ▼
[ FastAPI ] ──► HTTP endpoints
    │
    ▼
[ Chat UI ] ──► browser
```

## Folder structure and what goes where

```
pebble/
├── README.md              ← you are here
├── requirements.txt       ← dependencies (filled in)
├── .gitignore             ← filled in
├── config.py              ← hyperparameters dataclass / settings
│
├── pebble/                ← the model library (pure PyTorch, no web code)
│   ├── __init__.py        ← package exports
│   ├── tokenizer.py       ← text ↔ token IDs, save/load vocabulary
│   ├── model.py           ← causal self-attention, transformer block, full model
│   ├── dataset.py         ← corpus splitting, sliding windows, batch sampling
│   ├── trainer.py         ← training/eval loop, checkpoint save/load
│   └── generate.py        ← next-token sampling, temperature, top-k
│
├── api/                   ← FastAPI serving layer
│   ├── __init__.py        ← package marker
│   ├── main.py            ← create the app, mount static files, include routers
│   ├── schemas.py         ← Pydantic request/response models
│   └── chat.py            ← chat endpoint(s) and model-loading dependency
│
├── web/                   ← the ChatGPT-like frontend (no build step)
│   ├── index.html         ← page structure: message list, input box, send button
│   ├── styles.css         ← layout and chat-bubble styling
│   └── app.js             ← call the API, append messages, handle streaming
│
├── scripts/               ← command-line entry points
│   ├── prepare_data.py    ← download or preprocess a corpus into data/
│   ├── train.py           ← train a model and write a checkpoint
│   └── sample.py          ← quick terminal-based generation from a checkpoint
│
├── data/                  ← training corpora go here (text files are gitignored)
└── checkpoints/           ← model weights + tokenizer/fit artifacts (gitignored)
```

## Dependencies

Listed in `requirements.txt`:

**Model & training**
- `torch` — the CPU-only build is pinned to avoid downloading multi-gigabyte CUDA packages on a machine with no NVIDIA GPU
- `numpy` — array utilities
- `tqdm` — training progress bar
- `matplotlib` — loss curves

**API**
- `fastapi` — the web framework; gives you routing, validation, and interactive docs at `/docs` for free
- `uvicorn` — the ASGI server that actually runs the app
- `pydantic` — request/response schemas (ships with FastAPI, listed explicitly)
- `httpx` — for testing endpoints locally with FastAPI's test client

**Frontend**
- None. Plain HTML, CSS, and JavaScript are enough; FastAPI can serve them as static files. No React/Vite/npm required for a first version.

## Setup

```bash
cd ~/Youcode/pebble
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

(A plain `python3 -m venv .venv` + `pip install -r requirements.txt` works too.)

## Planned commands

These are the commands the finished project should support — you decide the actual CLI flags and behavior:

```bash
# 1. Fetch a corpus (e.g. TinyShakespeare) into data/
python scripts/prepare_data.py

# 2. Train and save a checkpoint
python scripts/train.py

# 3. Quick generation in the terminal
python scripts/sample.py

# 4. Start the API server
uvicorn api.main:app --reload

# 5. Open the chat UI in a browser
#    http://127.0.0.1:8000/       → chat interface
#    http://127.0.0.1:8000/docs   → interactive API docs
```

## API design (a suggested contract)

You are free to change this, but a sensible minimal surface is:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serve the chat UI |
| `GET` | `/health` | Report whether a model is loaded |
| `POST` | `/chat` | Accept a prompt + generation settings, return generated text |
| `POST` | `/chat/stream` | Same, but stream tokens back (SSE or WebSocket) for the typewriter effect |

A chat request would typically carry: the user's message, optional conversation history, `max_new_tokens`, `temperature`, and `top_k`. The response returns the assistant's text and maybe the updated history.

Things worth handling as you build it:
- Load the model **once** at startup, not on every request (FastAPI lifespan/startup hooks).
- Run generation in a worker thread or async wrapper so it does not block the event loop — CPU inference is slow.
- Keep conversation history client-side at first; add server-side sessions later if you need them.
- Consider a hard cap on generated length to avoid runaway CPU usage.

## Suggested build order

1. **Tokenizer** — round-trip a string through encode/decode.
2. **Dataset** — produce correct `(x, y)` shifted batches.
3. **Model** — forward pass returns logits with the right shape; verify the parameter count.
4. **Trainer** — overfit a tiny corpus first (loss should drop near zero). That proves the pipeline works before you spend an hour on a real run.
5. **Generation** — sample from a trained checkpoint, tune temperature/top-k.
6. **API** — one synchronous `/chat` endpoint, test it via `/docs`.
7. **Frontend** — minimal message list + input, then polish styling.
8. **Streaming** — upgrade `/chat` to stream tokens for the ChatGPT feel.

## References

- Andrej Karpathy — *Let's build GPT: from scratch* (YouTube) and the nanoGPT repository
- *Attention Is All You Need* — Vaswani et al., 2017
- FastAPI documentation — `https://fastapi.tiangolo.com`
- Uvicorn documentation — `https://www.uvicorn.org`
