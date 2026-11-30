import torch

from nawa.model import GPT


def tiny_model():
    torch.manual_seed(0)
    return GPT(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)


def test_forward_shapes_and_loss():
    model = tiny_model()
    x = torch.randint(0, 32, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 32)
    assert loss.item() > 0


def test_loss_is_none_without_targets():
    logits, loss = tiny_model()(torch.randint(0, 32, (1, 16)))
    assert logits.shape == (1, 16, 32)
    assert loss is None


def test_generate_appends_tokens_and_keeps_the_prompt():
    model = tiny_model()
    prompt = torch.randint(0, 32, (1, 4))
    out = model.generate(prompt, max_new_tokens=5)
    assert out.shape == (1, 9)
    assert torch.equal(out[:, :4], prompt)


def test_future_tokens_do_not_change_past_logits():
    """The causal mask must hide position t+1 and beyond from position t."""
    model = tiny_model().eval()
    x = torch.randint(0, 32, (1, 16))
    changed = x.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 32
    with torch.no_grad():
        a = model(x)[0]
        b = model(changed)[0]
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-5)


def test_kv_cache_matches_full_forward():
    """Cached incremental decoding must produce the same logits as one pass."""
    model = tiny_model().eval()
    seq = torch.randint(0, 32, (1, 12))
    with torch.no_grad():
        full = model(seq)[0]
        first, caches = model.forward_cached(seq[:, :5], [None] * len(model.blocks))
        rest, _ = model.forward_cached(seq[:, 5:], caches)
    assert torch.allclose(full, torch.cat([first, rest], dim=1), atol=1e-5)
