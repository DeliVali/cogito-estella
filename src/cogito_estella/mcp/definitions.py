"""Where a name is defined. "AsyncClient" or "how does RotatingFileHandler roll over?" asks
about a symbol, and word counts rank its uses above the one line that defines it."""
from __future__ import annotations

import re
from pathlib import PurePosixPath

DEFINITIONS = 3                 # definition lines a reply puts first
_TYPES = ("class|struct|interface|trait|enum|union|object|module|protocol|defmodule|defprotocol|"
          "actor|record|newtype|data|type|typedef|namespace")
_CALLABLES = "def|defp|defmacro|func|fn|fun|function|macro_rules!|sub"
_VALUES = "const|static|let|val|var|#define|define"
# `class ABSL_LOCKABLE Mutex`, `func (e *Engine) Run`, `defmodule Ecto.Changeset`, `fun <T> of`
_BETWEEN = r"(?:\([^)]*\)\s*|<[^>]*>\s*|[A-Z][A-Z0-9_]+(?:\([^)]*\))?\s+|\*)*(?:\w+(?:::|\.|\\))*"
_WORD = re.compile(r"[A-Za-z_$][\w$]*(?:(?:::|\.|->|#|\\)[A-Za-z_$][\w$]*)*")
_TESTS = re.compile(r"(?:^|[/_.\-])(?:tests?|specs?|mocks?|examples?|benchmarks?)(?:[/_.\-]|$)", re.IGNORECASE)


def asked_names(question: str) -> list[str]:
    """The code names in a question: the question itself when it is one word, else the words
    written like code (`snake_case`, `camelCase`, `a::b`, in backticks) or capitalized after
    the first word. A plain word of a sentence is not a name."""
    q = question.strip().strip("?.!\"'` ")
    if _WORD.fullmatch(q):
        found = [q]
    else:
        found = []
        for i, m in enumerate(_WORD.finditer(question)):
            w = m.group()
            quoted = question[max(0, m.start() - 1):m.start()] == "`"
            if quoted or "_" in w.strip("_") or re.search(r"::|->|[a-z0-9][A-Z]|\w\.\w", w) \
                    or (i > 0 and w[0].isupper() and len(w) > 2):
                found.append(w)
    out = []
    for w in found:
        name = re.split(r"::|\.|->|#|\\", w)[-1]          # `Rack::Response` defines `Response`
        if len(name) > 1 and name not in out:
            out.append(name)
    return out


def _kinds(name: str) -> list[re.Pattern]:
    end = re.escape(name) + r"(?![\w$])"
    return [re.compile(rf"(?:^|[\s(])(?:{words})\s+{_BETWEEN}{end}")
            for words in (_TYPES, _CALLABLES, _VALUES)] + \
        [re.compile(rf"^(?:(?:module\.)?exports\.)?{end}\s*(?:=[^=]|\(\)\s*\{{)")]


def definition_lines(names: list[str], texts: list[str], sources: list[str],
                     is_code) -> list[int]:
    """Indices of the lines that define `names`, the likeliest first: types before functions
    before values, a file named after the symbol first, tests and forward declarations last."""
    found = []
    for order, name in enumerate(names):
        kinds, low = _kinds(name), name.lower().replace("_", "")
        for i, line in enumerate(texts):
            if name not in line or len(line) > 400 or not is_code(sources[i]):
                continue
            kind = next((k for k, rx in enumerate(kinds) if rx.search(line)), None)
            if kind is None:
                continue
            stem = PurePosixPath(sources[i]).name.split(".")[0].lower()
            found.append((bool(_TESTS.search(sources[i])), line.rstrip().endswith(";") and kind < 2,
                          kind, stem.replace("_", "").replace("-", "") != low, order,
                          len(sources[i]), i))
    return [f[-1] for f in sorted(found)[:DEFINITIONS]]
