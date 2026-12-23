"""Every sentence of the corpus in one flat order, with the indexes a question reads.

It follows the documents instead of being rebuilt after each change: an agent edits one
file and asks, and reading a whole repository's words again cost seconds every time."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from cogito_estella.mcp.rank import LexicalScorer

RETIRED_MAX = 20_000            # retired rows kept before the index is packed again


class Universe:
    """`texts` and `keys` (source, sentence number) in corpus order, `starts` with each
    source's first row, `lex` over the same rows, and the embedded rows as one matrix.

    A change replaces the lists rather than editing them: a question being answered in
    another thread keeps the ones it started with."""

    def __init__(self, token_sets: Callable[[str, list[str]], list]):
        self._token_sets = token_sets              # (source, texts) -> tokens per sentence
        self.texts: list[str] = []
        self.keys: list[tuple[str, int]] = []
        self.starts: dict[str, int] = {}
        self.lex = LexicalScorer()
        self._held: dict[str, tuple[list, int]] = {}     # source -> its sentences, its slot
        self._matrix: tuple | None = None

    def sync(self, docs: dict[str, dict]) -> bool:
        """Follow `docs` (source -> {"sents": [(text, offset), ...]}). A document whose
        sentences are another list than before is read again. Returns whether any changed."""
        gone = [s for s, (sents, _) in self._held.items()
                if s not in docs or docs[s]["sents"] is not sents]
        gone_set = set(gone)
        new = [s for s in docs if s not in self._held or s in gone_set]
        if not gone and not new:
            return False
        for src in gone:
            sents, slot = self._held.pop(src)
            self.lex.retire(slot, self._token_sets(src, [t for t, _ in sents]))
        if self.lex.slots - self.lex.n > max(RETIRED_MAX, self.lex.n):
            self.lex, self._held, new = LexicalScorer(), {}, list(docs)
        for src in new:
            sents = docs[src]["sents"]
            self._held[src] = (sents, self.lex.add(
                self._token_sets(src, [t for t, _ in sents])))
        self._lay_out(set(new))
        return True

    def _lay_out(self, new: set[str]) -> None:
        texts: list[str] = []
        keys: list[tuple[str, int]] = []
        starts: dict[str, int] = {}
        old = self.starts
        run: list[int] | None = None               # neighbors that did not change move at once

        def flush():
            nonlocal run
            if run:
                texts.extend(self.texts[run[0]:run[1]])
                keys.extend(self.keys[run[0]:run[1]])
                run = None

        for src, (sents, _) in self._held.items():
            n = len(sents)
            if src in new:
                flush()
                starts[src] = len(texts)
                texts.extend(t for t, _ in sents)
                keys.extend((src, i) for i in range(n))
                continue
            at = old[src]
            if run and run[1] == at:
                starts[src] = len(texts) + at - run[0]
                run[1] = at + n
            else:
                flush()
                starts[src] = len(texts)
                run = [at, at + n]
        flush()
        self.texts, self.keys, self.starts = texts, keys, starts
        self._matrix = None

    def row(self, key: tuple[str, int]) -> int | None:
        """The row of a (source, sentence number) key, or None."""
        start = self.starts.get(key[0])
        return None if start is None or not 0 <= key[1] < len(self._held[key[0]][0]) \
            else start + key[1]

    def matrix(self, emb: dict[str, np.ndarray]) -> tuple:
        """(vectors, their rows, whether each row has one), or three None without vectors.
        Only the embedded rows: code has none, and is most of a repository."""
        blocks = tuple((s, b) for s, b in emb.items() if s in self.starts)
        if not blocks:
            return None, None, None
        last = self._matrix
        if last is None or len(last[0]) != len(blocks) \
                or any(a[1] is not b[1] for a, b in zip(last[0], blocks, strict=True)):
            dim = blocks[0][1].shape[1]
            vectors, rows = [], []
            for src, block in blocks:
                n = min(block.shape[0], len(self._held[src][0]))
                if block.shape[1] == dim and n:
                    vectors.append(block[:n])
                    rows.append(np.arange(n) + self.starts[src])
            has = np.zeros(len(self.texts), dtype=bool)
            at = np.concatenate(rows) if rows else np.zeros(0, dtype=np.intp)
            has[at] = True
            mat = np.concatenate(vectors).astype(np.float32) if vectors \
                else np.zeros((0, dim), dtype=np.float32)
            self._matrix = (blocks, mat, at, has)
        return self._matrix[1:]
