import torch

from nawa.dataset import Dataset, tokenize_corpus
from nawa.tokenizer import SPECIAL, Tokenizer


def make_corpus(tmp_path):
    text = ("Hello there." + SPECIAL + "Once upon a time." + SPECIAL) * 60
    text_path = tmp_path / "corpus.txt"
    text_path.write_text(text, encoding="utf-8")
    return text, text_path


def test_tokenize_corpus_writes_tokens_and_tokenizer(tmp_path):
    text, text_path = make_corpus(tmp_path)
    tokens_path = tmp_path / "tokens.bin"
    tokenizer_path = tmp_path / "tokenizer.json"

    tokenizer, n_tokens = tokenize_corpus(text_path, tokenizer_path, tokens_path)

    assert tokenizer_path.exists() and tokens_path.exists()
    assert n_tokens == len(tokenizer.encode(text))
    assert Tokenizer.load(tokenizer_path).vocab == tokenizer.vocab


def test_split_happens_at_a_document_boundary(tmp_path):
    _, text_path = make_corpus(tmp_path)
    tokens_path = tmp_path / "tokens.bin"
    tokenize_corpus(text_path, tmp_path / "tokenizer.json", tokens_path)

    data = Dataset(tokens_path, val_fraction=0.2)

    assert 0 < data.split < len(data.tokens)
    assert data.tokens[data.split - 1] == 0  # the split follows <|endoftext|>


def test_batch_is_shifted_by_one_token(tmp_path):
    _, text_path = make_corpus(tmp_path)
    tokens_path = tmp_path / "tokens.bin"
    tokenize_corpus(text_path, tmp_path / "tokenizer.json", tokens_path)

    data = Dataset(tokens_path, val_fraction=0.2)
    x, y = data.get_batch("train", batch_size=4, block_size=8)

    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
