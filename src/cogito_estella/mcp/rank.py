"""Sentence scorers for `ask`: lexical IDF overlap and SONAR cosine, both in [0, 1]
plus a provenance bonus for sentences that back a retrieved fact."""
from __future__ import annotations

import math
import re
import unicodedata
from array import array
from collections.abc import Iterable, Sequence

import numpy as np

PROVENANCE_BONUS = 0.3
MIN_SINGULAR = 3        # strip a trailing plural `s` only above this length
_ES_PLURAL = ("ches", "shes", "sses", "xes", "zes")

_FUNCTION_WORDS = """
a about above after again against all also am among an and any are as at be because been
before being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers him his how i if in into is it its itself
just may me might more most must my no nor not now of off on once only or other others ought
our out over own per same shall she should so some such than that the their them then there
these they this those through to too under until up us very via was we were what when where
which while who whom why will with within without would you your
"""
STOPWORDS = frozenset(_FUNCTION_WORDS.split())

_WORD = re.compile(r"[a-z0-9][a-z0-9\-]*")


def singular(word: str) -> str:
    """One canonical singular form: questions and sentences must agree on it,
    so -es/-ies plurals cannot resolve to a different token than their singular."""
    if len(word) <= MIN_SINGULAR or not word.endswith("s"):
        return word
    if word.endswith("ies") and len(word) > MIN_SINGULAR + 1:
        return word[:-3] + "y"
    if word.endswith(_ES_PLURAL):
        return word[:-2]
    if word.endswith("ss"):        # loss, class: not a plural
        return word
    return word[:-1]


def singular_forms(word: str) -> list[str]:
    """Lookup keys for an exact-match dictionary, most likely first: the word,
    its canonical singular, and the two blind strips as a last resort."""
    out = [word]
    if len(word) <= MIN_SINGULAR or not word.endswith("s") or word.endswith("ss"):
        return out
    for cand in (singular(word), word[:-1], word[:-2] if word.endswith("es") else ""):
        if len(cand) > 1 and cand not in out:
            out.append(cand)
    return out


# scripts written without spaces between words: a run of them is indexed as overlapping
# character pairs, the usual unit for retrieval in Chinese, Japanese and Thai
_UNSPACED = ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF),
             (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2FFFF))
PREFIX = 4                      # chars of a non-ASCII word also indexed as its stem
_FOLD_BELOW = 0            # accents are kept: folding them cost Vietnamese and Greek answers


def _unspaced(ch: str) -> bool:
    o = ord(ch)
    return o >= _UNSPACED[0][0] and any(lo <= o <= hi for lo, hi in _UNSPACED)


def _words(text: str) -> list[str]:
    """Unicode words of `text`: letters, digits and combining marks of any script (a Hindi
    or Thai vowel sign belongs to its word), inner hyphens kept, accents folded on Latin
    and Greek so `canción` and `cancion` meet; unspaced scripts yield character pairs."""
    text = unicodedata.normalize("NFKC", text.lower())
    out: list[str] = []
    word: list[str] = []
    run: list[str] = []

    def flush():
        if word:
            out.append("".join(word).strip("-"))
            word.clear()
        if run:
            out.extend(["".join(run)] if len(run) == 1 else
                       [run[i] + run[i + 1] for i in range(len(run) - 1)])
            run.clear()

    for ch in unicodedata.normalize("NFKD", text):
        cat = unicodedata.category(ch)
        if cat == "Mn" and word and ord(word[-1][-1]) < _FOLD_BELOW:
            continue                                   # an accent on a Latin/Greek letter
        if cat[0] == "M":                              # a mark belongs to its letter
            if run:
                run[-1] += ch
            elif word:
                word.append(ch)
            continue
        if cat[0] in "LN":
            if _unspaced(ch):
                if word:
                    flush()
                run.append(ch)
            else:
                if run:
                    flush()
                word.append(ch)
        elif ch == "-" and word:
            word.append(ch)
        else:
            flush()
    flush()
    return [unicodedata.normalize("NFC", w) for w in out if w]


class _Memo(dict):
    """A dict that computes a missing value once. A corpus repeats its words: looking the
    canonical form up is several times faster than deriving it, and indexing is mostly that."""

    LIMIT = 400_000                 # entries; hashes and ids must not fill the memory

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def __missing__(self, key):
        if len(self) >= self.LIMIT:
            self.clear()
        value = self[key] = self._fn(key)
        return value


def _content(raw: str) -> str:
    """The token of one lowercase word, or "" for a function word."""
    tok = "" if raw in STOPWORDS else singular(raw)
    return "" if tok in STOPWORDS else tok


_CONTENT = _Memo(_content)


def _inflected(chunk: str) -> tuple[str, ...]:
    """The tokens of a piece of text without spaces, any script. A short prefix stands in
    for a stem: inflected and compound words still meet (XQuAD: +2-9 pts)."""
    return tuple(t for w in _words(chunk)
                 for x in ((w, w[:PREFIX]) if len(w) > PREFIX + 1 else (w,))
                 if (t := _CONTENT[x]))


_INFLECTED = _Memo(_inflected)
_CHUNK_MEMO = 40                # characters; a longer run without spaces is not seen twice


def tokenize(text: str) -> list[str]:
    """Lowercase content words, singularized; function words dropped. ASCII text takes
    the original path unchanged; any other text is split by `_words`."""
    if text.isascii():
        return [t for t in map(_CONTENT.__getitem__, _WORD.findall(text.lower())) if t]
    return [t for c in text.split()
            for t in (_INFLECTED[c] if len(c) <= _CHUNK_MEMO else _inflected(c))]


_CODE_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")
_NOT_ALNUM = re.compile(r"[^A-Za-z0-9]+")


def code_terms(line: str, path: str) -> str:
    """What a code line is searched by: its text, its identifiers split at camelCase and
    snake_case boundaries (`timeoutSeconds` -> timeout seconds) and its file path words."""
    parts = _CAMEL.sub(r"\1 \2", line)
    return f"{line} {_NOT_ALNUM.sub(' ', parts)} {_NOT_ALNUM.sub(' ', path)}"


_CODE_TOKENS = _Memo(lambda word: frozenset(tokenize(code_terms(word, ""))))


def code_token_sets(lines: Sequence[str], path: str) -> list[set[str]]:
    """`set(tokenize(code_terms(line, path)))` for every line of one file, word by word."""
    where = frozenset(tokenize(_NOT_ALNUM.sub(" ", path)))
    return [where.union(*map(_CODE_TOKENS.__getitem__, _CODE_WORD.findall(line)))
            if line.isascii() else set(tokenize(code_terms(line, path))) for line in lines]


def rank(scores: Sequence[float], k: int | None = None) -> list[int]:
    """Indices by score descending; ties keep sentence order."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    return (order if k is None else order[:k]).tolist()


def rank_positive(scores, k: int | None = None) -> list[int]:
    """`rank` over the entries above zero. A question touches a small part of a large
    corpus, and only that part is worth sorting."""
    scores = np.asarray(scores, dtype=float)
    hit = np.flatnonzero(scores > 0)
    if k is not None and hit.size > 4 * k:         # everything that ties with the k-th stays
        kth = np.partition(scores[hit], hit.size - k)[hit.size - k]
        hit = hit[scores[hit] >= kth]
    order = hit[np.argsort(-scores[hit], kind="stable")]
    return (order if k is None else order[:k]).tolist()


def _boost(scores, indices: Iterable[int] | None):
    for i in set(indices or ()):
        if 0 <= i < len(scores):
            scores[i] += PROVENANCE_BONUS
    return scores


class LexicalScorer:
    """IDF-weighted question/sentence token overlap, normalized by the question's own IDF mass.

    An inverted index: a question reads only the rows its words occur in, and sentences come
    and go without the rest being read again. Rows keep the order they were added in; the
    scores skip the retired ones."""

    def __init__(self, sentences: Sequence[str] = ()) -> None:
        self._rows: dict[str, array] = {}          # token -> slots of the sentences holding it
        self._alive = np.zeros(0, dtype=bool)      # slot -> still in the corpus
        self.df: dict[str, int] = {}
        self.n = 0
        if len(sentences):
            self.add([set(tokenize(s)) for s in sentences])

    @property
    def slots(self) -> int:
        return self._alive.size

    @property
    def alive(self) -> np.ndarray:
        """Whether each slot is still in the corpus."""
        return self._alive

    def add(self, token_sets: Sequence[Iterable[str]]) -> int:
        """Append sentences given as token sets; returns the slot of the first one."""
        first, rows, df = self._alive.size, self._rows, self.df
        for slot, toks in enumerate(token_sets, start=first):
            for t in toks:
                have = rows.get(t)
                if have is None:
                    rows[t] = array("i", (slot,))
                    df[t] = 1
                else:
                    have.append(slot)
                    df[t] += 1
        self._alive = np.concatenate([self._alive, np.ones(len(token_sets), dtype=bool)])
        self.n += len(token_sets)
        return first

    def retire(self, first: int, token_sets: Sequence[Iterable[str]]) -> None:
        """Take out the sentences added at `first`; `token_sets` are the ones they came with."""
        self._alive[first:first + len(token_sets)] = False
        self.n -= len(token_sets)
        for toks in token_sets:
            for t in toks:
                self.df[t] -= 1

    @property
    def idf(self) -> dict[str, float]:
        return {t: self.idf_of(t) for t, d in self.df.items() if d}

    def idf_of(self, token: str) -> float:
        d = self.df.get(token, 0)
        return math.log((self.n + 1) / (d + 1)) + 1

    def scores(self, question: str, boost: Iterable[int] | None = None) -> np.ndarray:
        """One score per sentence, in corpus order."""
        q = dict.fromkeys(tokenize(question), 1.0)         # a repeated token weighs once
        denom = sum(self.idf_of(t) for t in q)
        out = self.weigh(q) / denom if denom > 0 else np.zeros(self._alive.size)
        if self.n != out.size:
            out = out[self._alive]
        return _boost(out, boost)

    def weigh(self, tokens: dict[str, float]) -> np.ndarray:
        """The weighted IDF of the tokens each slot holds, retired slots included."""
        out = np.zeros(self._alive.size)
        for t, weight in tokens.items():
            rows = self._rows.get(t)
            if rows is not None:                   # a copy: a held buffer blocks the next add
                out[np.array(rows, dtype=np.intp)] += weight * self.idf_of(t)
        return out

    def score(self, question: str, boost: Iterable[int] | None = None) -> list[float]:
        return self.scores(question, boost).tolist()

    def holding(self, tokens: Iterable[str]) -> np.ndarray:
        """Rows, in corpus order, whose sentence has every one of `tokens`."""
        found = None
        for t in tokens:
            rows = np.array(self._rows.get(t, ()), dtype=np.intp)
            found = rows if found is None else np.intersect1d(found, rows)
        if found is None:
            return np.arange(self.n)
        found = found[self._alive[found]]
        return found if self.n == self._alive.size else (np.cumsum(self._alive) - 1)[found]


class SonarScorer:
    """Cosine between the question embedding and each sentence embedding, mapped to [0, 1].
    `embeddings` is [N, D], L2-normalized, in sentence order; `encode(texts) -> ndarray`."""

    def __init__(self, embeddings, encode) -> None:
        self.emb = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        self.encode = encode
        self.n = 0 if self.emb.size == 0 else self.emb.shape[0]

    def score(self, question: str, boost: Iterable[int] | None = None) -> list[float]:
        if self.n == 0:
            return _boost([], boost)
        q = np.asarray(self.encode([question]), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm:
            q /= norm                                      # a stray scale must not skew cosine
        cos = np.clip(self.emb @ q, -1.0, 1.0)             # float16 storage overshoots +-1
        return _boost(((cos + 1.0) / 2.0).tolist(), boost)
