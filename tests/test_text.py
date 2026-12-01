import numpy as np

from biprism.text import Tfidf, tokens


def test_tokens():
    assert tokens("Hello, World! it's 5") == ["hello", "world", "it's", "5"]


def test_tfidf_shapes_norm_and_unknown_words():
    docs = ["red apple pie", "red apple tart", "red cherry pie", "blue apple pie"] * 2
    enc = Tfidf(min_df=2).fit(docs)
    X = enc.transform(["red apple", "zzz unknown"])
    assert X.shape == (2, len(enc.vocab_))
    assert np.isclose(np.linalg.norm(X[0]), 1.0)
    assert not X[1].any()


def test_no_labels_needed_and_vocab_is_frequency_ordered():
    enc = Tfidf(min_df=1, max_features=2).fit(["a a b", "a c", "a b"])
    assert list(enc.vocab_) == ["a", "b"]
