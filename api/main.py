"""FastAPI server: load one checkpoint at startup, expose /chat, serve the UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from nawa.generate import generate_text, load_model, load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "checkpoints"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    checkpoint = next(
        (p for p in (CHECKPOINTS / "best.pt", CHECKPOINTS / "last.pt") if p.exists()), None
    )
    if checkpoint:
        state["model"], ckpt = load_model(checkpoint)
        state["tokenizer"] = load_tokenizer(ckpt, checkpoint)
    yield
    state.clear()


app = FastAPI(title="nawa", lifespan=lifespan)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(250, ge=1, le=600)
    temperature: float = Field(0.8, gt=0, le=2)
    top_k: int = Field(40, ge=0, le=200)


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"ok": "model" in state}


@app.post("/chat")
def chat(req: ChatRequest):
    if "model" not in state:
        raise HTTPException(503, "no checkpoint loaded; run scripts/train.py first")
    text = generate_text(
        state["model"],
        state["tokenizer"],
        req.prompt,
        req.max_new_tokens,
        req.temperature,
        req.top_k,
    )
    return {"text": text}
