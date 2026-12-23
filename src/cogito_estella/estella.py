"""The shortest way in: `Estella("docs/").context(question)`.

A harness that wants the passages of its documents that answer a question, without MCP,
without a model download and in a few hundred tokens instead of the whole file."""
from __future__ import annotations

import importlib.util
from argparse import Namespace
from pathlib import Path

from cogito_estella.mcp.server import (
    ASK_BUDGET_MAX,
    DEFAULT_BUDGET,
    DEFAULT_SCORER,
    with_context,
)
from cogito_estella.mcp.store import GraphStore
from cogito_estella.mcp.vectors import lite_factory
from cogito_estella.memory import RELEVANT, Memory


class Estella:
    """Documents indexed for questions.

    `Estella("docs/", "notes.md")` indexes files or directories (any text file, html, pdf) with
    the lite index: spaCy only, ready in seconds. `full=True` loads the graph model instead
    (needs `pip install 'cogito-estella[full]'`). `save_to=".cogito"` keeps the index on
    disk so the next run does not index unchanged files again. The lite index adds
    multilingual sentence vectors (a 118 MB model, fetched once) so a question can find a
    passage in another language; `vectors=False` leaves them out. Every question first reads
    again the files that changed; files that .gitignore excludes are left out unless
    `gitignore=False`.

    `memory=".cogito"` (a folder, a file, or a `Memory`) also keeps what is said: hand every
    message to `remember`, ask with `recall`, and `context` adds the past messages that bear
    on the question."""

    def __init__(self, *paths, full: bool = False, budget: int = DEFAULT_BUDGET,
                 save_to: str | Path | None = None, vectors: bool | None = None,
                 gitignore: bool = True, memory: str | Path | Memory | None = None):
        if full:
            from cogito_estella.mcp.server import build_extractor
            from cogito_estella.mcp.weights import ensure_spacy_model, resolve
            weights = resolve(None, None)
            ensure_spacy_model()
            ns = Namespace(device=None, encoder=None, download=True)
            factory = lambda: build_extractor(weights, ns)
            full_factory = None
        else:
            factory = lite_factory(vectors)
            full_factory = self._full_loader() if importlib.util.find_spec("torch") else None
        self.budget = budget
        self.memory = memory if memory is None or isinstance(memory, Memory) else Memory(memory)
        self.store = GraphStore(extractor_factory=factory, full_factory=full_factory,
                                path=Path(save_to) / "graph.json" if save_to else None,
                                gitignore=gitignore)
        self.store.load()
        for p in paths:
            self.add(p)

    @staticmethod
    def _full_loader():
        def load():
            from cogito_estella.mcp.server import build_extractor
            from cogito_estella.mcp.weights import ensure_spacy_model, resolve
            weights = resolve(None, None)
            ensure_spacy_model()
            return build_extractor(weights, Namespace(device=None, encoder=None, download=True))
        return load

    def add(self, path_or_text: str | Path, name: str = "") -> None:
        """Index a file, a directory, or raw text (named `name`)."""
        from cogito_estella.mcp.server import _existing_path  # raw text is never a path
        p = path_or_text if isinstance(path_or_text, Path) else _existing_path(path_or_text)
        if p is not None:
            self.store.ingest_path(p)
        else:
            self.store.ingest_text(str(path_or_text), name or f"text{len(self.store.docs) + 1}")

    def deep(self) -> None:
        """Load the graph model once and add facts and encoder ranking to what is indexed.
        It stays loaded: later lite and deep calls cost the same. Raises RuntimeError when
        the `[full]` extra is not installed."""
        why = self.store.use_full()
        if why:
            raise RuntimeError(why)

    def ask(self, question: str, deep: bool = False) -> str:
        """The passages that answer `question`, one `[file § section] passage` per line.
        `deep=True` first calls `deep()`."""
        self.store.refresh()
        if deep:
            self.deep()
        return self.store.ask_compact(question, self.budget, DEFAULT_SCORER,
                                      widen_to=min(2 * self.budget, ASK_BUDGET_MAX))

    def context(self, question: str, *, exclude=()) -> str:
        """`question` preceded by those passages, and by what memory holds about it: send it
        to any model as the user message. `exclude`: ids of messages the model still sees."""
        docs = self.ask(question) if self.store.docs else ""
        past = self.memory.recall(question, relevant=RELEVANT, exclude=exclude) \
            if self.memory is not None else ""
        return with_context(question, docs, past)

    def _remembers(self) -> Memory:
        if self.memory is None:
            raise RuntimeError('no memory: open it with Estella(..., memory=".cogito")')
        return self.memory

    def remember(self, text: str, **about) -> str:
        """Keep one message (`session`, `speaker`, `id`, `at`); returns its id."""
        return self._remembers().remember(text, **about)

    def recall(self, question: str, **options) -> str:
        """The past messages that answer `question`, dated, oldest first; "" if none."""
        return self._remembers().recall(question, **options)

    def forget(self, id=None, *, session: str | None = None) -> int:
        """Delete messages by id, or a whole session; returns how many."""
        return self._remembers().forget(id, session=session)
