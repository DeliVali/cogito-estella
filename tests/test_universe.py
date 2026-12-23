"""The sentence index follows the documents; it must answer as one built from nothing."""
import random

import numpy as np
import pytest

import cogito_estella.mcp.universe as universe_mod
from cogito_estella.mcp.rank import (
    LexicalScorer,
    code_terms,
    code_token_sets,
    rank,
    rank_positive,
    tokenize,
)
from cogito_estella.mcp.store import GraphStore, TextOnlyExtractor, _parts
from cogito_estella.mcp.universe import Universe

WORDS = ["alpha", "beta", "gamma", "delta", "parser", "timeout", "retry", "cache", "index", "vector", "paper", "ledger"]


def sentences(rng, n):
    return [(" ".join(rng.choices(WORDS, k=4)), 0) for _ in range(n)]


def by_words(_src, texts):
    return [set(tokenize(t)) for t in texts]


@pytest.mark.parametrize("retired_max", [0, 20_000])       # packed at once, and never
def test_a_followed_index_equals_a_fresh_one(monkeypatch, retired_max):
    monkeypatch.setattr(universe_mod, "RETIRED_MAX", retired_max)
    rng, docs, u = random.Random(3), {}, Universe(by_words)
    for step in range(60):
        name = f"d{rng.randrange(8)}"
        docs.pop(name, None)
        if rng.random() < 0.7:
            docs[name] = {"sents": sentences(rng, rng.randrange(1, 6))}
        u.sync(docs)
        fresh = Universe(by_words)
        fresh.sync(docs)
        assert (u.texts, u.keys, u.starts) == (fresh.texts, fresh.keys, fresh.starts)
        assert u.lex.score("parser timeout") == pytest.approx(fresh.lex.score("parser timeout"))
        assert u.lex.idf == pytest.approx(fresh.lex.idf)
        assert u.lex.holding(["cache"]).tolist() == fresh.lex.holding(["cache"]).tolist()
        emb = {s: np.full((len(d["sents"]), 2), i, dtype=np.float16)
               for i, (s, d) in enumerate(docs.items()) if i % 2 == 0}
        for a, b in zip(u.matrix(emb), fresh.matrix(emb), strict=True):
            assert (a is None and b is None) or np.array_equal(a, b)


def test_a_question_in_flight_keeps_the_corpus_it_started_with():
    u, docs = Universe(by_words), {"a": {"sents": [("alpha", 0)]}}
    u.sync(docs)
    texts, keys = u.texts, u.keys
    docs["b"] = {"sents": [("beta", 0)]}
    u.sync(docs)
    assert texts == ["alpha"] and keys == [("a", 0)] and u.texts == ["alpha", "beta"]


def test_a_retired_sentence_leaves_the_counts():
    lex = LexicalScorer(["the parser", "a cache"])
    first = lex.add([{"parser"}])
    assert lex.df["parser"] == 2
    lex.retire(first, [{"parser"}])
    assert lex.df["parser"] == 1 and lex.n == 2 and len(lex.score("parser")) == 2


@pytest.mark.parametrize("line", ["def parseHTTPHeader(self, raw_bytes):", "x = foo-barBaz",
                                  "const año = 'mañana'; // retryPolicy", "", "}"])
def test_code_words_are_read_as_one_text(line):
    path = "src/MyFile_test.py"
    assert set(code_token_sets([line], path)[0]) == set(tokenize(code_terms(line, path)))


def test_rank_positive_is_rank_without_the_zeros():
    rng = random.Random(5)
    for k in (1, 3, None):
        scores = [rng.choice([0.0, 0.0, 0.2, 0.5, 0.9]) for _ in range(80)]
        assert rank_positive(scores, k) == [i for i in rank(scores) if scores[i] > 0][:k]


def test_a_text_over_the_limit_of_spacy_is_read_in_parts(monkeypatch):
    monkeypatch.setattr("cogito_estella.mcp.store.SPACY_MAX", 40)
    text = "The first line is here.\nThe second one follows it.\nAnd a third.\n" + "x" * 90
    assert "".join(_parts(text)) == text and max(map(len, _parts(text))) <= 40
    st = GraphStore(extractor=TextOnlyExtractor())
    st.ingest_text(text, "long.txt")
    assert [t for t, _ in st.docs["long.txt"]["sents"]][:2] == [
        "The first line is here.", "The second one follows it."]


def test_a_refresh_does_not_write_the_index_after_every_edit(tmp_path, monkeypatch):
    f = tmp_path / "docs" / "a.md"
    f.parent.mkdir()
    f.write_text("The port is 1.")
    st = GraphStore(extractor=TextOnlyExtractor(), path=tmp_path / "graph.json")
    st.ingest_path(f.parent)
    st._save_cost = 1e6                            # as if the last write had been very slow
    writes = []
    monkeypatch.setattr(st, "save", lambda: writes.append(1))
    f.write_text("The port is 22.")
    assert st.refresh() == 1 and not writes and "22" in st.ask_compact("which port?")
    st._save_cost = 0.0
    assert st.refresh() == 0 and writes == [1]     # the pending change is written later
