# Building Pebble: A Step-by-Step Guide

> **Note:** this is the original scaffold curriculum, kept for background reading.
> The finished implementation and the practical, up-to-date guide are in
> [`README.md`](README.md). Some statements below ("every file is empty") are no
> longer true.

This document is the curriculum for this project. It explains **every topic you will touch**, what each thing *is*, why it exists, and **how to implement it yourself**. It deliberately contains **no finished code** — every file in this repo is empty on purpose. Use this as a reference while you write your own versions.

Read it in order the first time. After that, use it as a lookup table.

---

## Table of contents

1. [The big picture](#1-the-big-picture)
2. [Phase 0 — Foundations](#2-phase-0--foundations)
3. [Phase 1 — Tokenization](#3-phase-1--tokenization)
4. [Phase 2 — Data pipeline](#4-phase-2--data-pipeline)
5. [Phase 3 — The transformer](#5-phase-3--the-transformer)
6. [Phase 4 — Training](#6-phase-4--training)
7. [Phase 5 — Generation](#7-phase-5--generation)
8. [Phase 6 — Evaluation](#8-phase-6--evaluation)
9. [Phase 7 — FastAPI backend](#9-phase-7--fastapi-backend)
10. [Phase 8 — Chat interface](#10-phase-8--chat-interface)
11. [Phase 9 — Scaling and upgrades](#11-phase-9--scaling-and-upgrades)
12. [Debugging playbook](#12-debugging-playbook)
13. [Glossary](#13-glossary)
14. [Suggested timeline](#14-suggested-timeline)
15. [Resources](#15-resources)

---

## 1. The big picture

A language model is a machine that answers one question repeatedly:

> **Given the tokens so far, what token comes next?**

Everything else is plumbing around that question.

The full pipeline you will build:

```
Raw text
  → token IDs                       (tokenizer.py)
  → fixed-size input/target pairs   (dataset.py)
  → model predicts next-token logits (model.py)
  → loss compares logits to truth    (trainer.py)
  → optimizer updates weights        (trainer.py)
  → repeat many times                (train.py)
  → sample from the trained model    (generate.py / sample.py)
  → serve over HTTP                  (api/)
  → chat in a browser                (web/)
```

Two important mental models:

- **Training is compression.** The model's weights are a lossy compressed representation of the text distribution it saw. It does not store sentences; it stores statistical patterns that make likely sentences more probable.
- **Generation is sampling.** The model outputs a probability distribution over the vocabulary. Picking from it repeatedly produces text. There is no "thought" happening — just conditioned probability.

Your model will be *tiny* (~1M parameters) compared to commercial models (~100B+). That is fine. The concepts are identical; only the scale differs.

---

## 2. Phase 0 — Foundations

You do not need a math degree, but you need fluency in four ideas.

### 2.1 Vectors, matrices, and tensors

- A **scalar** is one number. A **vector** is a list of numbers. A **matrix** is a 2-D grid. A **tensor** is the general term for any number of dimensions.
- In deep learning, everything is a tensor: a token becomes a vector, a batch of 32 sequences of 128 tokens becomes a 3-D tensor of shape `(32, 128, embedding_dim)`.
- **Matrix multiplication** is the core operation: it mixes information between dimensions. A layer is mostly "multiply by a learned matrix, add a bias, apply a nonlinearity".

**How to learn it:** be able to reason about shapes. Before writing any layer, write down the input shape and desired output shape on paper. Most bugs are shape bugs.

### 2.2 Probability

- The model outputs **logits**: arbitrary real numbers, one per vocabulary token.
- **Softmax** converts logits into probabilities: `p_i = exp(z_i) / Σ_j exp(z_j)`. Probabilities are positive and sum to 1.
- **Cross-entropy loss** for the correct token at index `t` is `-log(p_t)`. If the model assigns high probability to the right answer, loss is near 0; if it assigns near-zero probability, loss is huge.

**How to learn it:** convince yourself that minimizing `-log(p_correct)` is the same as maximizing `p_correct`.

### 2.3 Derivatives and gradient descent

- A **derivative** tells you how much a function changes when you nudge one input.
- The **gradient** is the vector of all derivatives of the loss with respect to all model weights. It points "uphill"; moving in the opposite direction reduces loss.
- **Gradient descent**: `weights = weights - learning_rate × gradient`.
- **Backpropagation** is just the chain rule applied efficiently through the network. PyTorch computes it for you with a single backward call — your job is only to set up the computation graph correctly.

**How to learn it:** understand that PyTorch records operations as a graph, and `.backward()` walks it in reverse accumulating gradients.

### 2.4 PyTorch basics you will use

| Concept | What it is | Where you use it |
|---|---|---|
| `Tensor` | multi-dimensional array with autograd | everywhere |
| `nn.Module` | base class for layers/models | `model.py` |
| `nn.Linear` | learned affine transform | attention, FFN, LM head |
| `nn.Embedding` | lookup table: ID → vector | token/position embeddings |
| `nn.LayerNorm` | normalizes activations across features | every block |
| `nn.Dropout` | randomly zeroes activations during training | regularization |
| `nn.Parameter` | tensor registered as a learnable weight | custom layers |
| optimizer | updates weights from gradients | `trainer.py` |
| `no_grad` | disables graph building for inference | eval + generation |

**How to learn it:** build a trivial 1-layer network that learns `y = 2x` before touching transformers. If you can do that, you can do this.

---

## 3. Phase 1 — Tokenization

**File:** `pebble/tokenizer.py`

### What it is

Text cannot be fed into a neural network directly. A tokenizer converts strings into integer IDs and back. The set of all possible IDs is the **vocabulary**.

### Why it matters

The tokenizer determines:

- **Vocabulary size** → size of the model's first and last layers
- **Sequence length** → how many tokens fit in the context window
- **Meaning density** → one token might be a character, a word piece, or a whole word

### Options

| Scheme | Unit | Pros | Cons |
|---|---|---|---|
| Character-level | one character | Tiny vocab (~65), trivial to implement | Long sequences, weak semantics |
| Word-level | one word | Short sequences | Huge vocab, can't handle unseen words |
| BPE | subword pieces | Balanced, handles rare/unseen words | More code to write |
| Byte-level BPE | byte sequences | No unknown tokens at all | Larger vocab (~256 base) |

### How to do it (start with character-level)

1. Read your corpus and collect the set of unique characters.
2. Sort them for determinism and build two mappings: character → integer and integer → character.
3. `encode(text)` walks characters and returns IDs. `decode(ids)` walks IDs and concatenates characters.
4. Add special tokens when you need them: padding (`<PAD>`), beginning-of-sequence (`<BOS>`), end-of-sequence (`<EOS>`), unknown (`<UNK>`). Reserve IDs for them before real characters.
5. Implement `vocab_size` as a property, plus `save()` and `load()` so training and inference agree on the same mapping.

**Critical rule:** save the tokenizer alongside the checkpoint. A model trained with vocabulary A is meaningless with vocabulary B.

**Upgrade path:** once the pipeline works, implement BPE: start with individual characters, repeatedly find the most frequent adjacent pair, merge it into a new token, and record the merge rules until you reach your target vocabulary size.

---

## 4. Phase 2 — Data pipeline

**Files:** `scripts/prepare_data.py`, `pebble/dataset.py`

### What it is

Training data is a long stream of token IDs. The dataset turns that stream into many overlapping fixed-length examples.

### Concepts

**Autoregressive supervision.** There is no separate labeling step. Take a window of tokens `x`; the target `y` is the same window shifted left by one position. At every position the model learns to predict the next token from all previous ones.

**Context length (`block_size`).** The maximum number of tokens the model can see at once. Longer context = more information but quadratically more attention compute.

**Sliding window.** From a stream of length `N` and context `T`, you can create roughly `N - T` training examples by sliding a start index forward.

**Batching.** Process several examples at once for efficiency. A batch of shape `(B, T)` means `B` sequences, each `T` tokens long.

**Train/validation split.** Hold out the last 10% of the corpus. Train on the first 90%. Never train on validation data — it is your only honest measure of generalization.

**Shuffling.** Sample random window start positions each batch so the model does not see data in a fixed order.

### How to do it

`prepare_data.py`:
1. Define a source (a URL to a small public corpus, or a path to your own `.txt`).
2. Download/read it, do minimal cleanup (normalize line endings, strip junk), and write UTF-8 text into `data/`.
3. Print the character count so you know what you are working with.

`dataset.py`:
1. Accept an encoded token list and a `block_size`.
2. Convert it to a 1-D integer tensor once (fast).
3. Expose `__len__` as `len(data) - block_size`.
4. Provide a `get_batch(batch_size, device)` method:
   - sample random start indices,
   - gather `x` windows and the matching `y` windows shifted by one,
   - stack them into 2-D tensors and move to the target device.
5. Provide a `split_text()` helper that slices a string into train and validation portions.

**Sanity check before moving on:** take one batch and manually verify that `y[0][i] == x[0][i+1]` for every position. If this is wrong, nothing downstream will work.

---

## 5. Phase 3 — The transformer

**File:** `pebble/model.py`

This is the heart of the project. Build it in small pieces and unit-test each piece's output shape.

### 5.1 Embeddings

**What it is.** A learned lookup table mapping each token ID to a dense vector of size `n_embd`. Similar tokens end up with similar vectors after training.

**Positional embeddings.** Attention has no inherent notion of order, so you must inject position information:
- *Learned positional embeddings*: a second lookup table indexed by position 0…block_size-1. Simplest to implement.
- *Sinusoidal*: fixed sine/cosine patterns. No learned parameters, generalizes to longer sequences.
- *RoPE*: rotates queries and keys by position. Used in modern models; more advanced.

**How to do it:** create two embedding tables, add their outputs elementwise, apply dropout. Result shape: `(B, T, n_embd)`.

### 5.2 Self-attention

**The intuition.** For each token, compute three vectors:
- **Query (Q)**: "what am I looking for?"
- **Key (K)**: "what do I contain?"
- **Value (V)**: "what information will I pass on?"

Compare every query with every key via dot product. High scores mean "these tokens are relevant". Normalize scores with softmax, then take a weighted sum of values.

**The formula:**

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V
```

`d_k` is the key dimension. Dividing by `√d_k` keeps scores from growing large, which would saturate softmax and kill gradients.

**Causality.** A language model must not see the future. Apply a **causal mask**: set the score to negative infinity for all positions `j > i` before softmax, so those tokens get zero weight. This is what makes generation work left-to-right.

**How to do it:**
1. One linear layer produces Q, K, V together (3 × `n_embd` outputs), then split.
2. Reshape into `(B, heads, T, head_size)` so each head works independently.
3. Compute scores, mask, softmax, multiply by V.
4. Concatenate heads back to `(B, T, n_embd)` and apply a final linear projection.

### 5.3 Multi-head attention

**What it is.** Run several attention operations in parallel, each with its own learned projections and a smaller dimension (`n_embd / n_head`). Different heads can learn different relationships — syntax, coreference, position, etc.

**How to do it:** the reshape in the previous step is what creates heads. Concatenating and projecting blends their outputs.

### 5.4 Feed-forward network

**What it is.** A small two-layer MLP applied independently to each position: expand to ~4× `n_embd`, apply GELU, project back. This is where most of the model's parameters live and where nonlinearity enters.

**How to do it:** `Linear(n_embd → 4·n_embd)` → GELU → `Linear(4·n_embd → n_embd)` → dropout.

### 5.5 Residual connections and LayerNorm

**Residual (skip) connection:** `output = x + sublayer(x)`. It gives gradients a direct path backward, making deep networks trainable.

**LayerNorm:** normalizes activations across the feature dimension at each position, stabilizing training. Two placements exist:
- **Post-LN** (original Transformer): normalize after the residual add.
- **Pre-LN** (modern default): normalize *before* each sublayer. More stable; use this.

**How to do it:** a block is two residual sublayers:

```
x = x + attention( layernorm_1(x) )
x = x + feedforward( layernorm_2(x) )
```

Stack `n_layer` identical blocks.

### 5.6 The full model

**How to do it:**
1. Token embedding + position embedding → dropout.
2. Pass through the stack of blocks.
3. Final LayerNorm.
4. **LM head**: a linear layer from `n_embd` to `vocab_size`, producing logits for every token at every position.
5. **Weight tying**: reuse the token embedding matrix as the LM head's weight. This is standard in small LMs — it cuts parameters and often improves learning.
6. `forward(tokens, targets)` returns logits, and if targets are given, the cross-entropy loss (reshape logits and targets to 2-D first).

**Initialization.** Initialize weights from a small normal distribution (std ≈ 0.02), zero biases. Optionally scale the residual projections by `1 / √(2 · n_layer)` for stability.

**Parameter count.** Roughly `vocab × n_embd + n_layer × (12 × n_embd²) + 2 × block_size × n_embd`. With vocab 65, n_embd 128, 4 layers, that is about 0.8M parameters. Print this number in `train.py` — it is a good sanity check.

### 5.7 Generation method

**File:** `pebble/generate.py`

Add a method (or standalone function) that:
1. Takes a starting token sequence.
2. Crops it to `block_size` if needed.
3. Runs the forward pass, takes the logits at the **last position only**.
4. Applies temperature and top-k filtering (see Phase 5).
5. Softmax → sample one token.
6. Append it to the sequence.
7. Repeat `max_new_tokens` times.

Wrap it in `no_grad()` and set the model to eval mode so dropout is off.

---

## 6. Phase 4 — Training

**Files:** `pebble/trainer.py`, `scripts/train.py`, `config.py`

### 6.1 The objective, precisely

At each position `t`, the model sees tokens `0…t` and predicts token `t+1`. Cross-entropy over all positions and all batch items is the loss. Minimizing it is exactly maximum-likelihood training of the next-token distribution.

### 6.2 The optimizer

**AdamW** is the standard choice. Compared to plain Adam, it decouples weight decay from the gradient update, which generally generalizes better.

Key settings:
- **Learning rate** (~3e-4 for small models): too high → divergence; too low → no learning.
- **Weight decay** (~0.1): discourages overly large weights.
- **Gradient clipping** (~1.0): rescales gradients if their global norm exceeds a threshold, preventing exploding updates.

### 6.3 Learning-rate schedule

A constant LR works, but a **warmup + cosine decay** schedule is better:
- Ramp LR from near zero to peak over the first few hundred steps (warmup stabilizes early training).
- Then decay following a cosine curve to ~10% of peak by the end.

Implement this by computing an LR multiplier per step and assigning it to the optimizer's param groups.

### 6.4 Regularization

- **Dropout** (0.1): randomly zeroes activations during training only. Forces redundancy.
- **Weight decay**: see above.
- **Early stopping**: if validation loss stops improving, stop.

### 6.5 The training loop

Each iteration:

1. Sample a batch from the training dataset.
2. Forward pass → logits → loss.
3. Zero old gradients.
4. Backward pass → gradients.
5. Clip gradients.
6. Optimizer step → update weights.
7. Every `eval_interval` steps: compute loss on both train and validation batches with gradients disabled, log the numbers, and save a checkpoint if validation improved.

**Checkpoint contents:** model state dict, optimizer state (optional but useful for resuming), config/tokenizer info, current step, and loss history.

**`config.py`** should hold all hyperparameters in one dataclass so experiments are reproducible and you never have magic numbers scattered around.

**`train.py`** wires it together: seed everything, load text, build tokenizer → datasets → model → trainer, print the parameter count, run training, save the tokenizer next to the checkpoint.

### 6.6 How to know it is working

- Training loss should drop steeply at first, then slowly.
- Validation loss should track training loss with a small gap. If validation rises while training falls, you are overfitting.
- **The single best test**: overfit a tiny corpus (a few thousand characters) for a few hundred steps. Loss should go near zero and the model should reproduce that text. If it cannot even do that, your pipeline is broken.

---

## 7. Phase 5 — Generation

**File:** `pebble/generate.py`, `scripts/sample.py`

### 7.1 Decoding strategies

| Strategy | What it does | Result |
|---|---|---|
| Greedy | always pick highest-probability token | deterministic, often repetitive |
| Temperature | divide logits by T before softmax; T<1 sharpens, T>1 flattens | controls creativity |
| Top-k | keep only the k most likely tokens, zero the rest | avoids nonsense tokens |
| Top-p (nucleus) | keep the smallest set of tokens whose cumulative probability ≥ p | adaptive alternative to top-k |

Combine temperature with top-k for a good default (e.g. T=0.8, k=40).

### 7.2 Stopping

Stop when you reach `max_new_tokens`, or when an `<EOS>` token is generated, or both.

### 7.3 KV cache (optional but important)

At every generation step, recomputing attention over the whole prefix wastes work. Caching the Key and Value tensors from previous steps lets each new step attend to the cached history and compute only the new token. This turns generation from quadratic to roughly linear per step. Implement it after basic generation works.

### 7.4 `sample.py`

A CLI that loads a checkpoint + tokenizer, optionally accepts a prompt string, generates text, and prints it. Use it to eyeball quality after each training run.

---

## 8. Phase 6 — Evaluation

### 8.1 Quantitative

- **Loss** on the held-out validation split — the primary number.
- **Perplexity** = `exp(loss)`. Interpretation: "the model is as surprised as if it were choosing uniformly among N tokens". Lower is better. A loss of 2.0 ≈ perplexity 7.4.

### 8.2 Qualitative

Read samples. Check for:
- real words vs gibberish,
- basic grammar,
- local coherence over a paragraph,
- repetition loops.

### 8.3 Honest expectations

A 0.8M-parameter character model trained on Shakespeare will produce Shakespeare-*flavored* text — plausible words and rhythm, but no long-range logic or factual knowledge. That is the correct result. Judge it against that bar, not against a commercial chatbot.

---

## 9. Phase 7 — FastAPI backend

**Files:** `api/main.py`, `api/schemas.py`, `api/chat.py`

### 9.1 What FastAPI is

An ASGI web framework built on Starlette and Pydantic. You declare Python type-annotated functions for each route; FastAPI handles routing, request parsing, validation, serialization, and generates interactive docs automatically.

### 9.2 ASGI and uvicorn

**ASGI** is the interface between a Python web app and a server. **Uvicorn** is an ASGI server. You run the app with `uvicorn api.main:app --reload` during development.

### 9.3 Pydantic schemas

**What it is:** classes describing the shape of request and response JSON. FastAPI validates incoming data against them and returns a 422 error if it does not match.

**How to do it (`schemas.py`):** define a chat request model (message, optional history, `max_new_tokens`, `temperature`, `top_k`, with sensible defaults) and a chat response model (reply, maybe updated history). Use `Field` for descriptions and constraints.

### 9.4 App structure

`main.py`:
1. Create the `FastAPI` instance with a title and description.
2. Mount `web/` as static files so `/` serves `index.html`.
3. Include the chat router.
4. Add CORS middleware if you ever serve the frontend from a different origin.
5. Use the **lifespan** mechanism to load the model once at startup and store it in app state — never load a checkpoint per request.

`chat.py`:
1. Define a dependency (or read from app state) that returns the loaded model + tokenizer.
2. Define endpoints:
   - `GET /health` → simple status JSON.
   - `POST /chat` → validate request, encode prompt, generate, decode, return response.
3. Handle errors explicitly: model not loaded, prompt too long, generation failure.

### 9.5 Blocking inference and the event loop

Generation is CPU-heavy and **blocking**. If you write an `async def` route and call generation directly, you freeze the whole server for every user.

Fix it either by:
- declaring the route with plain `def` (FastAPI runs it in a worker thread), or
- wrapping generation in `run_in_threadpool` / `asyncio.to_thread`.

This is the single most common FastAPI mistake with ML models. Design for it from the start.

### 9.6 Streaming (the ChatGPT feel)

To show tokens as they are produced:

- **SSE (Server-Sent Events)**: return a `StreamingResponse` with `media_type="text/event-stream"`, yielding each token as it is generated. The browser reads the stream with `fetch` + `ReadableStream`.
- **WebSocket**: a persistent two-way connection. More complex, good for multi-turn interactive sessions.

Start with plain `/chat`. Add `/chat/stream` once the basic path works.

### 9.7 Testing

Use `httpx` with FastAPI's test client to call your endpoints without running a server. Verify validation errors, happy path, and the health check. The auto-generated docs at `/docs` are also a manual test console.

---

## 10. Phase 8 — Chat interface

**Files:** `web/index.html`, `web/styles.css`, `web/app.js`

Keep it plain — no framework, no build step.

### 10.1 Structure (`index.html`)

- A header with the model name.
- A scrollable message list container.
- A composer area: text input (or textarea) and a send button.
- A small note that the model is small and may produce odd text — sets honest expectations.

### 10.2 Styling (`styles.css`)

- Full-height layout, message list scrolls, composer pinned to the bottom.
- Two message variants: user and assistant, visually distinct (alignment + background).
- Typing indicator while waiting.
- Responsive down to phone width.

### 10.3 Behavior (`app.js`)

1. Keep conversation state as an array of `{role, content}` objects.
2. On submit: append the user message, render it, clear the input, show the loading indicator.
3. `fetch` your `/chat` endpoint with JSON body and correct `Content-Type`.
4. On response: append the assistant message, render it, remove the indicator, scroll to bottom.
5. Handle network errors and non-200 statuses visibly.
6. Disable the send button while generating to prevent overlapping requests.
7. Later: switch to a streaming reader that appends tokens to the assistant bubble as they arrive.

**Security note:** insert text with `textContent`, not raw HTML, so generated text cannot inject markup.

---

## 11. Phase 9 — Scaling and upgrades

Once the whole loop works end to end, improve it in this order:

1. **Better tokenizer** — implement BPE to handle more text with shorter sequences.
2. **Bigger corpus and more steps** — the biggest quality lever. More diverse data beats more layers.
3. **Better schedule** — warmup + cosine decay.
4. **Larger model** — 6 layers, 256 embedding dim, 8 heads, 256 context. Watch RAM and speed.
5. **Efficient training** — gradient accumulation (simulate larger batches), mixed precision if you get a GPU.
6. **Move to a GPU** — Google Colab's free T4 or a rented instance opens the 100M+ parameter range.
7. **Fine-tuning instead of pretraining** — load a small open model (Qwen2.5-0.5B, Llama 3.2 1B) and train it on your data with LoRA. Far better output for far less compute.
8. **Alignment concepts (study only)** — SFT, RLHF, DPO. Understand what they do even if you never implement them.

---

## 12. Debugging playbook

| Symptom | Likely cause | What to check |
|---|---|---|
| Loss is `NaN` | exploding gradients, bad LR, bad init | clip gradients, lower LR, check initialization |
| Loss never drops | wrong targets, broken mask, frozen weights | verify `y = x` shifted; inspect mask; check `requires_grad` |
| Output is gibberish | undertrained or tokenizer mismatch | overfit a tiny corpus; verify saved tokenizer matches checkpoint |
| Validation loss rises | overfitting | more dropout, weight decay, less training, more data |
| Model attends to future tokens | missing/incorrect causal mask | mask upper triangle to `-inf` before softmax |
| Server freezes during chat | blocking generation in `async def` | use `def` route or thread pool |
| CORS errors in browser | frontend on different origin | add `CORSMiddleware` |
| Shapes mismatch | reshape/transpose error | print shapes at each sublayer boundary |
| Generation loops forever | deterministic greedy decoding | raise temperature, use top-k, add EOS |

**The golden debugging move:** shrink everything. One layer, 32-token context, 200 characters of data. Make that work, then scale back up.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| Autoregressive | predicts each token from previous tokens only |
| Attention | weighted information routing based on query-key similarity |
| Backpropagation | chain rule through the computation graph |
| BPE | Byte-Pair Encoding, a subword tokenization algorithm |
| Causal mask | blocks attention to future positions |
| Checkpoint | saved model weights plus metadata |
| Cross-entropy | loss measuring how improbable the true token was |
| Embedding | learned vector representation of a token or position |
| Fine-tuning | further training a pretrained model on specific data |
| GELU | smooth activation function used in transformers |
| Gradient clipping | capping gradient norm to avoid exploding updates |
| Head | one independent attention computation |
| Inference | running the trained model to produce output |
| LayerNorm | per-token feature normalization |
| Logits | raw unnormalized model outputs |
| LM head | final linear layer mapping hidden states to vocabulary logits |
| Overfitting | memorizing training data instead of generalizing |
| Parameter | learned weight in the model |
| Perplexity | `exp(loss)`; effective number of choices per token |
| Positional encoding | information injected to give the model a sense of order |
| Residual connection | adding a sublayer's input to its output |
| Softmax | converts logits to a probability distribution |
| Temperature | scaling of logits before softmax to control randomness |
| Token | atomic unit the model processes |
| Transformer | neural architecture based entirely on attention and feedforward blocks |
| Weight decay | penalty on large weights, a form of regularization |
| Weight tying | sharing one matrix between input embedding and output head |

---

## 14. Suggested timeline

These are milestones, not deadlines. Do not move on until the current one genuinely works.

| Milestone | Deliverable | Success criterion |
|---|---|---|
| 1 | Foundations + `config.py` | Can explain tensors, softmax, cross-entropy, gradients |
| 2 | `tokenizer.py` | encode → decode round-trips exactly |
| 3 | `prepare_data.py` + `dataset.py` | `y` is `x` shifted by one; splits are disjoint |
| 4 | `model.py` (embeddings, one block) | Forward pass returns correct shapes |
| 5 | `model.py` (full stack) | Parameter count matches expectation; mask verified |
| 6 | `trainer.py` + `train.py` | Overfits a tiny corpus; loss curve printed |
| 7 | Real training run | Validation loss drops; checkpoints saved |
| 8 | `generate.py` + `sample.py` | Produces readable, style-consistent text |
| 9 | `api/` | `/chat` works via `/docs`; model loaded once; non-blocking |
| 10 | `web/` | Can chat in the browser; errors handled visibly |
| 11 | Streaming | Tokens appear progressively |
| 12 | Upgrades | BPE, LR schedule, larger model, GPU experiments |

---

## 15. Resources

**Core model**
- Andrej Karpathy — *Let's build GPT: from scratch, in code, spelled out* (YouTube). The single best companion to this project.
- *Attention Is All You Need* — Vaswani et al., 2017. The original transformer paper.
- nanoGPT — reference implementation to compare against *after* you write your own.

**PyTorch**
- Official PyTorch tutorials: tensors, `nn.Module`, autograd, training a classifier.

**FastAPI**
- `https://fastapi.tiangolo.com` — especially the sections on Pydantic models, lifespan events, streaming responses, and static files.

**Frontend**
- MDN guides on `fetch`, `ReadableStream`, and DOM text insertion.

**Study only (later)**
- Fine-tuning with LoRA / QLoRA
- RLHF and DPO for alignment
- Mixed precision training and gradient accumulation

---

## Final advice

Write one file at a time. Test it in isolation before connecting it to the next piece. Keep a notebook where you record what you changed and what happened to the loss. The goal is not to produce an impressive model — it is to understand every component well enough that you could explain it to someone else without notes.

That understanding is the actual product of this project.
