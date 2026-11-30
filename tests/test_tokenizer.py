import numpy as np
import pytest

from nawa.tokenizer import SPECIAL, Tokenizer

SAMPLE = "First Citizen:\nBefore we proceed any further, hear me speak.\n"


def test_round_trip():
    tok = Tokenizer.from_text(SAMPLE)
    ids = tok.encode(SAMPLE)
    assert isinstance(ids, np.ndarray)
    assert tok.decode(ids) == SAMPLE


def test_vocab_is_sorted_and_deterministic():
    a = Tokenizer.from_text(SAMPLE)
    b = Tokenizer.from_text(SAMPLE)
    assert a.vocab == b.vocab
    assert a.vocab[1:] == sorted(a.vocab[1:])


def test_special_token_is_one_id():
    text = "hello" + SPECIAL + "world"
    tok = Tokenizer.from_text(text)
    ids = tok.encode(text)

    assert tok.vocab[0] == SPECIAL
    assert (ids == 0).sum() == 1          # one id, not thirteen characters
    assert tok.decode(ids) == text
    assert len(ids) == len("hello") + 1 + len("world")


def test_special_marker_chars_do_not_leak_into_vocab():
    # The marker contains '<', '|' and '>'; none appear in this text otherwise.
    tok = Tokenizer.from_text("abc" + SPECIAL + "def")
    assert "<" not in tok.vocab and "|" not in tok.vocab and ">" not in tok.vocab


def test_no_special_token():
    tok = Tokenizer.from_text("abc", special=None)
    assert tok.special is None
    assert tok.vocab == ["a", "b", "c"]
    assert tok.decode(tok.encode("cab")) == "cab"


def test_unknown_character_raises_with_the_character():
    tok = Tokenizer.from_text("abc")
    with pytest.raises(ValueError, match="U\\+007A"):
        tok.encode("az")


def test_empty_string():
    tok = Tokenizer.from_text("abc")
    ids = tok.encode("")
    assert ids.shape == (0,)
    assert tok.decode(ids) == ""


def test_save_load_round_trip(tmp_path):
    tok = Tokenizer.from_text(SAMPLE)
    path = tmp_path / "tokenizer.json"
    tok.save(path)

    loaded = Tokenizer.load(path)
    assert loaded.vocab == tok.vocab
    assert loaded.special == tok.special
    assert loaded.decode(loaded.encode(SAMPLE)) == SAMPLE


def test_dtype_scales_with_vocab_size():
    small = Tokenizer.from_text("abcdef")
    assert small.dtype == np.uint8
    assert small.vocab_size <= 256


def test_real_corpus_round_trip():
    from pathlib import Path

    corpus = Path("data/tinystories.txt")
    if not corpus.exists():
        pytest.skip("corpus not prepared")

    text = corpus.read_text(encoding="utf-8")[:5000]
    tok = Tokenizer.from_text(corpus.read_text(encoding="utf-8"))
    assert tok.decode(tok.encode(text)) == text
