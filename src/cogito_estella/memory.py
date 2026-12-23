"""What was said, kept between sessions: `Memory(".cogito").recall("which port did we pick?")`.

A model forgets what leaves its context window, and everything when the session ends. A
harness hands every message to `remember` and gets back, for a question, the few hundred
tokens of past messages that answer it. No model runs: writing a message takes about a
millisecond, so it can sit on every turn.

One SQLite file per memory. Several processes may share it: each sees what the others
remember and forget at its next call."""
from __future__ import annotations

import itertools
import math
import os
import re
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from cogito_estella.mcp.rank import LexicalScorer, code_token_sets, rank_positive
from cogito_estella.mcp.tokens import ntok

FILE = "memory.db"
RECALL_BUDGET = 500             # tokens of one `recall`
PIECE = 320                     # characters of one searchable piece of a long message
MAX_SKIPS = 32                  # pieces too long for what is left before the fill stops
NOTHING = "Nothing in memory matches this."
HEAD = "From memory, oldest first:"

# The ranking. Fitted by hand on five of the ten LoCoMo conversations; the other five
# gave the same gain (bench/memory.py)
STEM = 5                        # letters a word is matched by: painted, painting, paint
WHOLE = 0.3                     # share of a word's weight that asks for the whole word
K1, B = 1.2, 0.4                # BM25's saturation and length normalization
FROM_PREVIOUS, FROM_NEXT = 0.5, 0.3       # an answer shares its words with the question before it
SESSION, SESSION_TOP = 0.5, 3   # share of the session's best messages each of its matches gets
SPEAKER = 0.25                  # more for messages of the person the question names
ASKING = 0.8                    # a message that only asks rarely holds the answer
# share of the question's words the best message (with its neighbors) must hold before memory
# is added that nobody asked for. LoCoMo: 91 % of the questions about a conversation pass,
# 12 % of those about another one, 44 % when the other one's names are put in them
RELEVANT = 0.6

_FUNCTION_WORDS = frozenset(["el", "la", "los", "las", "un", "una", "unos", "unas", "lo", "de", "del", "al", "en", "y", "o", "u", "que", "cual", "cuales", "como", "cuando", "donde", "quien", "quienes", "por", "para", "con", "sin", "sobre", "es", "son", "fue", "era", "eran", "ser", "esta", "estan", "estaba", "este", "esto", "estos", "estas", "ese", "esa", "eso", "esos", "esas", "hay", "le", "les", "se", "me", "te", "nos", "mi", "mis", "tu", "tus", "su", "sus", "mas", "pero", "si", "ya", "muy", "tambien", "os", "um", "uma", "uns", "umas", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "ao", "e", "ou", "quem", "qual", "onde", "quando", "com", "sem", "foi", "sao", "le", "la", "les", "un", "une", "des", "du", "et", "ou", "est", "sont", "qui", "quoi", "quel", "quelle", "dans", "sur", "pour", "avec", "sans", "ce", "cette"])
_MONTHS = ("january enero janeiro janvier", "february febrero fevereiro fevrier",
           "march marzo marco mars", "april abril avril", "may mayo maio mai",
           "june junio junho juin", "july julio julho juillet", "august agosto aout",
           "september septiembre setembro septembre", "october octubre outubro octobre",
           "november noviembre novembro novembre", "december diciembre dezembro decembre")
_ACCENTS = {c: None for c in range(0x300, 0x32C)}
_BREAK = re.compile(r"\n+|(?<=[.!?…])\s+|(?<=[。！？])")

_SCHEMA = """
create table if not exists memories(
  seq integer primary key autoincrement, id text not null unique, session text not null,
  speaker text not null, at real not null, text text not null);
create index if not exists by_session on memories(session);
create table if not exists compacted(session text primary key, at real not null);
create table if not exists forgotten(n integer primary key autoincrement, seq integer not null);
"""


@dataclass(frozen=True)
class Hit:
    """One remembered passage: the message it is from and how well it matched."""

    id: str
    session: str
    speaker: str
    at: float
    text: str
    score: float


@dataclass
class _Message:
    seq: int
    id: str
    session: str
    speaker: str
    at: float
    text: str
    rows: range                 # its pieces


def _fold(text: str) -> str:
    """`text` without Latin accents: people write "contraseña" and ask for "contrasena"."""
    return text if text.isascii() else unicodedata.normalize(
        "NFC", unicodedata.normalize("NFKD", text).translate(_ACCENTS))


def _words(text: str) -> set[str]:
    return {w for w in code_token_sets([_fold(text)], "")[0] if w not in _FUNCTION_WORDS}


def _stem(word: str) -> str:
    return word[:STEM] if word.isalpha() else word


@lru_cache(maxsize=4096)
def _date_words(day: str) -> frozenset[str]:
    year, month, _ = day.split("-")
    return frozenset([day, year, *map(_stem, _MONTHS[int(month) - 1].split())])


def _day(at: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(at))


def _moment(at) -> float:
    """Seconds since the epoch, from those, a datetime or an ISO 8601 string."""
    if at is None:
        return time.time()
    if isinstance(at, str):
        at = datetime.fromisoformat(at[:-1] + "+00:00" if at.endswith("Z") else at)
    return at.timestamp() if isinstance(at, datetime) else float(at)


def pieces(text: str) -> list[tuple[int, int]]:
    """Spans of `text` of about PIECE characters, cut at line and sentence ends. A long
    message is found, and paid for, by the part that answers."""
    if len(text) <= PIECE:
        return [(0, len(text))]
    cuts = [0, *(m.end() for m in _BREAK.finditer(text)), len(text)]
    out, start, end = [], 0, 0
    for a, b in itertools.pairwise(cuts):
        if b - start > PIECE and end > start:
            out.append((start, end))
            start = a
        while b - start > 2 * PIECE:               # one line without an end: cut at a space
            space = text.rfind(" ", start + 1, start + PIECE) + 1
            cut = space if space > start + 1 else start + PIECE
            out.append((start, cut))
            start = cut
        end = b
    if end > start:
        out.append((start, end))
    return [(a, b) for a, b in out if text[a:b].strip()]


class _Column:
    """A numpy column that grows by appending."""

    def __init__(self, dtype):
        self._a, self._n = np.zeros(1024, dtype=dtype), 0

    def append(self, value) -> None:
        if self._n == self._a.size:
            self._a = np.concatenate([self._a, np.zeros_like(self._a)])
        self._a[self._n] = value
        self._n += 1

    @property
    def values(self) -> np.ndarray:
        return self._a[:self._n]


class Memory:
    """Messages remembered across sessions, in the folder or file `path` (default
    `.cogito/memory.db`; ":memory:" keeps nothing on disk)."""

    def __init__(self, path: str | Path = ".cogito", budget: int = RECALL_BUDGET):
        self.budget = budget
        self.path = None if str(path) == ":memory:" else Path(path)
        if self.path is not None:
            if self.path.suffix != ".db":
                self.path = self.path / FILE
            folder = self.path.parent              # conversations: for their owner only,
            folder.mkdir(parents=True, exist_ok=True)              # and never in a commit
            if folder.name == ".cogito" and not (folder / ".gitignore").exists():
                (folder / ".gitignore").write_text("*\n", encoding="utf-8")
            self.path.touch(mode=0o600)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path or ":memory:", timeout=30.0,
                                   check_same_thread=False, isolation_level=None)
        self._db.execute("pragma journal_mode=wal")
        self._db.execute("pragma synchronous=normal")
        self._db.execute("pragma secure_delete=on")     # forgotten text leaves the file too
        self._db.executescript(_SCHEMA)
        self._version = None                       # sqlite's count of other writers' commits
        self._last = self._last_forgotten = 0
        self._messages: dict[int, _Message] = {}
        self._lex = LexicalScorer()
        self._of: list[int] = []                   # row -> the seq of its message
        self._span: list[tuple[int, int]] = []     # row -> its piece of the text
        self._length, self._tokens = _Column(np.int32), _Column(np.int32)
        self._session, self._speaker = _Column(np.int32), _Column(np.int32)
        self._prev, self._next = _Column(np.int64), _Column(np.int64)
        self._asks = _Column(bool)
        self._sessions: dict[str, int] = {}
        self._speakers: dict[str, int] = {}
        self._tail: dict[int, int] = {}            # session -> its last row
        self._sync(force=True)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __len__(self) -> int:
        with self._lock:
            self._sync()
            return len(self._messages)

    # -- writing ---------------------------------------------------------------------
    def remember(self, text: str, *, session: str = "", speaker: str = "",
                 id: str | None = None, at=None) -> str:
        """Keep one message; returns its id. `at` (now by default) is seconds, a datetime
        or an ISO 8601 string. An `id` seen before replaces its message."""
        return self.remember_all([{"text": text, "session": session, "speaker": speaker,
                                   "id": id, "at": at}])[0]

    def remember_all(self, items: Iterable[dict]) -> list[str]:
        """`remember` for many messages in one write; the keys are its parameters."""
        rows = []
        for item in items:
            text = str(item["text"]).strip()
            if text:
                rows.append((item.get("id"), str(item.get("session") or ""),
                             str(item.get("speaker") or ""), _moment(item.get("at")), text))
        ids = []
        with self._lock, self._write():
            for key, session, speaker, at, text in rows:
                key = str(key) if key is not None else f"m{os.urandom(6).hex()}"
                old = self._db.execute("select seq, session, speaker, text from memories "
                                       "where id = ?", (key,)).fetchone()
                ids.append(key)
                if old and old[1:] == (session, speaker, text):
                    continue
                if old:
                    self._drop([old[0]])
                self._db.execute("insert into memories(id, session, speaker, at, text) "
                                 "values (?, ?, ?, ?, ?)", (key, session, speaker, at, text))
        with self._lock:
            self._sync(force=True)
        return ids

    def forget(self, id: str | Iterable[str] | None = None, *,
               session: str | None = None) -> int:
        """Delete messages by id, or a whole session; returns how many. The text leaves the
        disk, and other processes on the same memory stop returning it."""
        if (id is None) == (session is None):
            raise ValueError("name what to forget: ids or one session")
        with self._lock:
            with self._write():
                if session is not None:
                    seqs = [r[0] for r in self._db.execute(
                        "select seq from memories where session = ?", (session,))]
                else:
                    ids = [id] if isinstance(id, str) else list(id)
                    seqs = [r[0] for i in ids for r in self._db.execute(
                        "select seq from memories where id = ?", (str(i),))]
                self._drop(seqs)
            if seqs:                               # the write-ahead log holds it as well
                self._db.execute("pragma wal_checkpoint(truncate)")
            self._sync(force=True)
        return len(seqs)

    def find(self, text: str) -> list[str]:
        """Ids of the messages that contain `text` as written."""
        with self._lock:
            return [r[0] for r in self._db.execute(
                "select id from memories where instr(text, ?) order by seq", (text,))]

    def compacted(self, session: str) -> None:
        """Note that the messages of `session` so far left the model's context window."""
        with self._lock:
            self._db.execute("insert or replace into compacted values (?, ?)",
                             (session, time.time()))

    def in_context(self, session: str) -> list[str]:
        """Ids of the messages of `session` the model still has in front of it: all of them,
        or the ones since the last `compacted`. For `recall(exclude=...)`."""
        with self._lock:
            since = self._db.execute("select at from compacted where session = ?",
                                     (session,)).fetchone()
            return [r[0] for r in self._db.execute(
                "select id from memories where session = ? and at >= ?",
                (session, since[0] if since else -1e18))]

    def _drop(self, seqs: list[int]) -> None:
        self._db.executemany("delete from memories where seq = ?", [(s,) for s in seqs])
        self._db.executemany("insert into forgotten(seq) values (?)", [(s,) for s in seqs])

    def _write(self):
        """One transaction, waiting for another process's to end."""
        db = self._db

        class _Transaction:
            def __enter__(self):
                db.execute("begin immediate")

            def __exit__(self, kind, *_):
                db.execute("rollback" if kind else "commit")

        return _Transaction()

    # -- the index -------------------------------------------------------------------
    def _sync(self, force: bool = False) -> None:
        """Read what this or another process wrote since the last call."""
        version = self._db.execute("pragma data_version").fetchone()[0]
        if not force and version == self._version:
            return
        self._version = version
        for n, seq in self._db.execute(
                "select n, seq from forgotten where n > ? order by n",
                (self._last_forgotten,)).fetchall():
            self._last_forgotten = n
            self._retire(seq)
        for row in self._db.execute(
                "select seq, id, session, speaker, at, text from memories where seq > ? "
                "order by seq", (self._last,)).fetchall():
            self._last = row[0]
            self._index(*row)

    def _index(self, seq, id, session, speaker, at, text) -> None:
        first = self._lex.slots
        spans = pieces(text)
        ses = self._sessions.setdefault(session, len(self._sessions))
        who = self._speakers.setdefault(_fold(speaker).lower(), len(self._speakers))
        extra = {_stem(w) for w in _words(speaker)}
        when = _date_words(_day(at))
        sets = []
        for k, (a, b) in enumerate(spans):
            words = _words(text[a:b])
            stems = {_stem(w) for w in words} | extra
            sets.append(stems | {f"={w}" for w in words if _stem(w) != w} | when)
            row = first + k
            self._of.append(seq)
            self._span.append((a, b))
            self._length.append(len(stems))
            self._tokens.append(ntok(text[a:b]) + 1)
            self._session.append(ses)
            self._speaker.append(who)
            self._asks.append(text[a:b].rstrip().endswith("?"))
            before = self._tail.get(ses, -1)
            self._prev.append(before)
            self._next.append(-1)
            if before >= 0:
                self._next.values[before] = row
            self._tail[ses] = row
        self._lex.add(sets)
        self._messages[seq] = _Message(seq, id, session, speaker, at, text,
                                       range(first, first + len(spans)))

    def _retire(self, seq: int) -> None:
        m = self._messages.pop(seq, None)
        if m is None:
            return
        extra, when = {_stem(w) for w in _words(m.speaker)}, _date_words(_day(m.at))
        sets = []
        for row in m.rows:
            a, b = self._span[row]
            words = _words(m.text[a:b])
            sets.append({_stem(w) for w in words} | {f"={w}" for w in words if _stem(w) != w}
                        | extra | when)
            before, after = self._prev.values[row], self._next.values[row]
            if before >= 0:
                self._next.values[before] = after
            if after >= 0:
                self._prev.values[after] = before
            elif self._tail.get(ses := int(self._session.values[row])) == row:
                if before >= 0:
                    self._tail[ses] = int(before)
                else:
                    del self._tail[ses]
        self._lex.retire(m.rows.start, sets)

    # -- reading ---------------------------------------------------------------------
    def _scores(self, question: str) -> tuple[np.ndarray, float]:
        """(a score per row, the share of the question's words the best row holds)."""
        words = _words(question)
        asked: dict[str, float] = {}
        for w in words:
            s = _stem(w)
            asked[s] = 1.0 - WHOLE if s != w else 1.0
        for w in words:
            if _stem(w) != w:
                asked[f"={w}"] = WHOLE
        # a word memory never saw weighs as one it saw once: in a young memory most are new
        rare = math.log((self._lex.n + 1) / 2) + 1 if self._lex.n else 0.0
        mass = sum(min(self._lex.idf_of(t), rare) * k for t, k in asked.items())
        raw, alive = self._lex.weigh(asked), self._lex.alive
        raw[~alive] = 0.0
        if not mass or not raw.any():
            return np.zeros(raw.size), 0.0
        length = self._length.values
        mean = max(float(length[alive].mean()), 1.0)
        base = raw * (K1 + 1) / (1 + K1 * (1 - B + B * length / mean))
        prev, nxt = self._prev.values, self._next.values
        near = lambda x, w_prev, w_next: (np.where(prev >= 0, w_prev * x[prev], 0.0)
                                          + np.where(nxt >= 0, w_next * x[nxt], 0.0))
        scores = base + near(base, FROM_PREVIOUS, FROM_NEXT)
        scores[~alive] = 0.0                       # forgotten, but still beside a match
        best = int(np.argmax(scores))
        match = float(raw[best] + near(raw, 1.0, 1.0)[best]) / mass
        scores = self._with_sessions(scores)
        named = [i for name, i in self._speakers.items()
                 if name and re.search(rf"\b{re.escape(name)}\b", _fold(question).lower())]
        if named:
            scores[np.isin(self._speaker.values, named)] *= 1 + SPEAKER
        scores[self._asks.values] *= ASKING
        return scores, min(match, 1.0)

    def _with_sessions(self, scores: np.ndarray) -> np.ndarray:
        """Each match plus a share of its session's best ones: a conversation about the
        subject is likelier to hold the answer than one that mentions it."""
        hit = np.flatnonzero(scores > 0)
        ses = self._session.values[hit]
        order = np.lexsort((-scores[hit], ses))
        hit, ses = hit[order], ses[order]
        starts = np.flatnonzero(np.r_[True, ses[1:] != ses[:-1]])
        sizes = np.diff(np.r_[starts, ses.size])
        place = np.arange(ses.size) - np.repeat(starts, sizes)
        top = np.add.reduceat(np.where(place < SESSION_TOP, scores[hit], 0.0), starts)
        out = scores.copy()
        out[hit] += SESSION * np.repeat(top / SESSION_TOP, sizes)
        return out

    def _pick(self, question, budget, session, exclude, since, until, relevant):
        """(rows for the reply in order of rank, their scores)."""
        self._sync()
        scores, match = self._scores(question)
        if relevant and (match < relevant or len(_words(question)) < 2):   # "thanks!"
            return [], scores
        skip = {str(i) for i in exclude}
        lo = -np.inf if since is None else _moment(since)
        hi = np.inf if until is None else _moment(until)
        only = None if session is None else \
            {session} if isinstance(session, str) else set(session)
        left, picked, skips = budget - ntok(HEAD), [], 0
        shown: set[tuple] = set()
        days: set[str] = set()
        for row in rank_positive(scores):
            m = self._messages[self._of[row]]
            if m.id in skip or not lo <= m.at <= hi or (only is not None and m.session not in only):
                continue
            a, b = self._span[row]
            key = (m.speaker, m.text[a:b])
            if key in shown:
                continue
            cost = int(self._tokens.values[row]) + (ntok(m.speaker) + 1 if m.speaker else 0) \
                + (0 if _day(m.at) in days else 8)
            if cost > left:
                skips += 1
                if skips >= MAX_SKIPS:
                    break
                continue
            skips = 0
            left -= cost
            shown.add(key)
            days.add(_day(m.at))
            picked.append(row)
        return picked, scores

    def search(self, question: str, *, budget: int | None = None, session=None,
               exclude: Iterable[str] = (), since=None, until=None,
               relevant: float = 0.0) -> list[Hit]:
        """The passages `recall` would show, best first, with the ids of their messages."""
        with self._lock:
            rows, scores = self._pick(question, budget or self.budget, session, exclude,
                                      since, until, relevant)
            out = []
            for row in rows:
                m = self._messages[self._of[row]]
                a, b = self._span[row]
                out.append(Hit(m.id, m.session, m.speaker, m.at, m.text[a:b].strip(),
                               round(float(scores[row]), 4)))
            return out

    def recall(self, question: str, *, budget: int | None = None, session=None,
               exclude: Iterable[str] = (), since=None, until=None,
               relevant: float = 0.0) -> str:
        """The past messages that answer `question`, dated, oldest first, within `budget`
        tokens; "" when nothing matches.

        `session` (one or several) keeps to those conversations and `exclude` leaves out
        messages by id, such as the ones still in the model's context. `relevant` (0 to 1)
        is the share of the question's words a match must hold to be worth showing."""
        budget = budget or self.budget
        with self._lock:
            rows, _ = self._pick(question, budget, session, exclude, since, until, relevant)
            while rows:
                text = self._render(rows)
                if ntok(text) <= budget:
                    return text
                rows = rows[:-1]                   # the line costs were an estimate
            return ""

    def _render(self, rows: list[int]) -> str:
        lines, day, last = [HEAD], None, None
        for row in sorted(rows, key=lambda r: (self._messages[self._of[r]].at, r)):
            m = self._messages[self._of[row]]
            a, b = self._span[row]
            text = m.text[a:b].strip("\n").rstrip()
            if last is not None and last == row - 1 and self._of[last] == self._of[row]:
                lines[-1] = lines[-1].removesuffix(" …") + "\n" + text      # the next piece
            else:
                if _day(m.at) != day:
                    day = _day(m.at)
                    lines.append(f"[{day}]")
                lines.append((f"{m.speaker}: " if m.speaker else "- ")
                             + ("… " if row > m.rows.start else "") + text.lstrip())
            if row < m.rows.stop - 1:
                lines[-1] += " …"
            last = row
        return "\n".join(lines)
