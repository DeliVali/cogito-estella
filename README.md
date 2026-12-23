# Cogito Estella (v0.22.0)

[![CI](https://github.com/DeliVali/cogito-estella/actions/workflows/ci.yml/badge.svg)](https://github.com/DeliVali/cogito-estella/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/cogito-estella)](https://pypi.org/project/cogito-estella/)
[![npm](https://img.shields.io/npm/v/cogito-estella)](https://www.npmjs.com/package/cogito-estella)
[![Python](https://img.shields.io/pypi/pyversions/cogito-estella)](https://pypi.org/project/cogito-estella/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/DeliVali/cogito-estella)

![cost](https://img.shields.io/badge/cost%20vs%20Read%2FGrep-3.7%C3%97%20lower%20%28Opus%2C%20long%20sessions%29-orange)
![accuracy](https://img.shields.io/badge/accuracy-39%2F40%20vs%2024%2F40-brightgreen)
![MCP](https://img.shields.io/badge/MCP-16%20clients-blue)
![lite](https://img.shields.io/badge/default%20index-no%20model%2C%20no%20torch-teal)
![code graph](https://img.shields.io/badge/code%20graph-tree--sitter-purple)
![formats](https://img.shields.io/badge/reads-code%2C%20docx%2C%20pptx%2C%20xlsx%2C%20pdf%2C%20epub-green)

<!-- mcp-name: io.github.DeliVali/cogito-estella -->

Context and memory for any agent harness. A model only knows what fits in its window, and
forgets it when the session ends. Estella keeps the rest outside and brings back the few
hundred tokens that answer the question at hand:

- **from your files**: point it at a folder of documents or code, and it returns only the
  lines that answer, each tagged with its file and section;
- **from past conversations** ([memory](#memory-for-any-harness)): hand it every message, and
  it returns the ones that answer, with their dates.

Neither spends LLM tokens or calls a model over the network. It plugs in over MCP, HTTP, a
command, Python or the hooks of Claude Code, Codex and Gemini CLI.

In long Claude Code sessions over a mixed project (code, PDF, Word, Excel, PowerPoint),
Opus answered 39 of 40 questions with Estella and 24 with its own `Read`/`Grep`, for
$4.97 instead of $18.34 ([measured](#measured)). That comparison leaves out the shell: an
agent that may run scripts opens those formats by itself and gets the same answers
([when it helps](#when-it-helps-and-when-it-does-not)).

## When it helps, and when it does not

- **It helps** agents without a shell (Claude Desktop, chat apps, restricted setups), small
  local models that cannot hold whole files, folders that mix code with Word, Excel,
  PowerPoint and PDF, and questions in one language over documents in another.
- **It does not help** a strong model with a shell on a small project. We gave Claude
  subagents 12 questions over two Python packages and three office files, two runs with
  Estella and two without: 12 of 12 every time, for the same tokens (138k to 140k).
- **For code alone**, look at [Semble](https://github.com/MinishLab/semble) too: see
  [Measured](#measured).

## Quick start

```bash
pip install cogito-estella          # Python 3.10-3.13, no GPU, no torch
cogito-estella setup docs/          # registers the server with the agents on this machine
```

`setup` finds the agents installed here (Claude Code, Claude Desktop, Cursor, VS Code,
Windsurf, Gemini CLI, Kiro, Antigravity, Cline, Roo Code, Zed, Copilot CLI, Qwen Code,
Amazon Q, Codex, opencode), shows the change, asks before writing and backs up every
file it touches. Where a client allows it, the read-only tools are pre-approved, so
`ask` runs without a confirmation prompt.

Other ways in:

| From | Command |
| :--- | :--- |
| No install | `uvx cogito-estella setup docs/` |
| Node / TypeScript | `npx -y cogito-estella setup docs/` (runs the Python package; needs `uv`) |
| Any MCP client | `cogito-estella setup --print`, or `{"command": "cogito-mcp", "args": ["docs/"]}` |
| Any language over HTTP | `cogito-mcp docs/ --http 8765`: MCP at `/mcp`, `POST /ask` and `POST /context` with `{"question": "..."}` |
| Any language, one shot | `cogito-estella context docs/ "When did the embargo end?"` |
| Python | see below |

```python
from cogito_estella import Estella

docs = Estella("docs/")                       # indexed in seconds
docs.ask("When did the embargo end?")         # the lines that answer it
docs.context("When did the embargo end?")     # the question with its lines, for any model
```

```
[1973_oil_crisis.txt] By the end of the embargo in March 1974, the price of oil had risen ...
```

The HTTP server has no authentication: keep it on localhost or behind your own proxy.

**Which tools to give the agent?** For reading a project, `ask` alone measured best: with
the agent's own file tools added next to it, accuracy stayed the same and tokens rose
14 to 28 %, and a small local model lost a quarter of its answers to reading whole files.
Keep the file tools for editing. Many small models never call a tool at all; send them
`docs.context(question)` as the user message, or use the server's `context` prompt.

## Memory for any harness

```python
from cogito_estella import Memory

memory = Memory(".cogito")                              # one SQLite file, kept between sessions
memory.remember("Staging listens on 5433, 5432 was taken.",
                session="monday", speaker="assistant")  # every message, about 0.2 ms each
memory.recall("which port is staging on?")              # about 1 ms
```

```
From memory, oldest first:
[2026-03-05]
user: Which port does the staging database use?
assistant: Staging listens on 5433, 5432 was taken.
```

A harness calls `remember` on each message and puts `recall(question)`, or
`context(question)`, in front of the next one. It never needs the model to decide to look.
What matters in practice:

- **Only what is no longer in view.** `recall(q, exclude=ids)` leaves out the messages still
  in the context window. After a compaction, stop excluding the ones that were folded away.
- **Only when it bears on the question.** `context` (and `recall(q, relevant=0.6)`) add
  nothing to "thanks!" or to a question memory knows nothing about.
- **Scopes.** `session=` (one or several), `since=` and `until=`.
- **Forgetting is real.** `forget(id)` or `forget(session=...)` removes the text from the
  answers, from the disk, and from other processes using the same memory.
- **Several agents, one memory.** Processes that open the same folder see each other's
  messages at the next call.

`Estella("docs/", memory=".cogito").context(question)` answers from both the documents and
the memory.

| From | Command |
| :--- | :--- |
| Any MCP client | `cogito-mcp docs/ --memory`, or `cogito-mcp --memory` alone: tools `recall`, `remember`, `forget` (193 tokens of definitions). `cogito-estella setup docs/ --memory` writes it |
| Any language over HTTP | `cogito-mcp --memory --http 8765`: `POST /remember` with `{"text", "session", "speaker", "id", "at"}` or `{"messages": [...]}`, `POST /recall` with `{"question", "session", "exclude", "budget"}`, `POST /forget` |
| Any language, one shot | `cogito-estella remember "..."` (`-` reads JSON lines), `recall "..."`, `forget --id ID` |
| Claude Code, Codex, Gemini CLI | `cogito-estella hook --print claude-code` (or `codex`, `gemini`) prints the hooks to add |

With the hooks the agent needs no tool call: every prompt and every final answer is
remembered, and a prompt that past sessions bear on gets up to 300 tokens of them, about a
quarter of a second later. Messages of the current session are left out until it is
compacted. Strings that look like keys or passwords are replaced by `[secret]` before they
are stored; that is a net with holes, not a guarantee. The file is readable by its owner
only and `.cogito` keeps itself out of git. `--memory-dir ~/.cogito` shares one memory
between projects.

The search is by words (any script, inflected forms meet by their first five letters), so a
paraphrase that shares no word with what was said is missed. Memory stores what was said, not
what is true: replies come dated and in order so that the later statement is seen last.

## What it reads

- Text and code in any language: `.py`, `.ts`, `.kt`, `.swift`, `.java`, `.go`, `.dart`,
  `.json`, `.yaml`, `Dockerfile`, `Podfile`... Binary files are recognized by content, not
  by extension.
- Documents: Markdown, HTML, PDF, Word, PowerPoint, Excel, OpenDocument,
  EPUB, RTF, email (`.eml`) and Jupyter notebooks.
- A folder walk skips what `.gitignore` excludes, `.git`, `.env`, `.venv`, `node_modules`,
  build output and files over 2 MB, and keeps `.github`, `.gitlab`, `.circleci` and
  `.devcontainer`. A folder you name is indexed even when git ignores it;
  `--no-gitignore` (`Estella(..., gitignore=False)`) reads everything else too.

The index follows your files. Before each answer Estella compares names, sizes and times,
reads again what changed and drops what was deleted, so an agent never gets back a line it
has just replaced.

Prose is split into sentences and keeps its Markdown heading path
(`[CHANGELOG.md § 0.9.0] …`). Code is split into lines, and a line is found by its words,
the parts of its identifiers (`timeoutSeconds` by "timeout") and its file path. When the question names a
symbol (`AsyncClient`), the line that defines it comes first. In a
reply, code lines are grouped under their file, in file order, with their line numbers:

```
[httpx/_config.py]
  246: DEFAULT_TIMEOUT_CONFIG = Timeout(timeout=5.0)
  247: DEFAULT_LIMITS = Limits(max_connections=100, max_keepalive_connections=20)
```

Human languages too, and across them: the lite index keeps a multilingual sentence vector
next to each sentence (multilingual-e5-small, run with ONNX Runtime and quantized to int8
on first use: 118 MB, fetched once), so a Spanish question finds the English passage. On
XQuAD (the same 1,190 questions in each language, 300-token replies) the answer reaches
the reply:

| Question → documents | Words only (`--no-vectors`) | With vectors (default) |
| :--- | ---: | ---: |
| English → English | 95.2 % | 97.8 % |
| Spanish → Spanish | 92.0 % | 95.5 % |
| Arabic → Arabic | 71.9 % | 82.1 % |
| Chinese → Chinese | 76.8 % | 79.2 % |
| Thai → Thai | 62.9 % | 63.4 % |
| Spanish → English | 43 % | 96.6 % |
| Chinese → English | 14 % | 95.1 % |
| English → Chinese | 15 % | 84.5 % |

The two rankings take turns in the reply, and the vectors rank alone when few of the
question's words occur in the documents. The reply's confidence (`p=`, and the "Low
confidence" line) stays the words' own: when the words find nothing the vectors still
bring the passages on the topic, but the reply stays under the low mark, since a passage
on the topic is not an answer (an unanswerable question about a page's own topic scores
as high as an answered one). Such replies widen to 600 tokens, which is why a question in
another language costs 350-540 tokens. Vectors cost indexing time (about 3,400 English
tokens a second on 4 CPU cores) and 25-80 ms per question. Offline, or without the model, the index serves words only and says so on stderr;
`--no-vectors`, `Estella(..., vectors=False)` or `COGITO_VECTORS=0` turn them off. The
graph model of the full server is English-only.

## Lite and full

The lite index is the default and needs no torch. The full server adds a local model that
turns documents into a knowledge graph.

| | Lite (default) | Full (`pip install "cogito-estella[full]"`) |
| :--- | :--- | :--- |
| Finding the answer for `ask` | IDF shortlist and a small learned re-ranker, in turns with multilingual sentence vectors | IDF shortlist and the learned re-ranker, with the encoder similarity as one of its features |
| Knowledge graph | none | prose: facts extracted by the model; code: definitions, calls, imports, inheritance by syntax |
| Start-up | about a second; indexing ~3,400 tokens/s | loads a 1.9 GB encoder (GPU optional) |
| Tools | `ask`, `context` | also `query`, `provenance`, `search`, `entities`, Neo4j export |

Both modes start from a lexical shortlist ordered by a 12-feature learned scorer. The large
model's job is the graph, not the search; as a ranking signal it adds under a point on
prose and hurts on code, so code is never ranked with it. Across languages it is no match
for the lite vectors: Spanish questions over English text 65 % against 96 %, English over
English 82 % against 98 % when it ranks alone. The agent
reading the reply does the understanding and rephrases when a reply misses.

Start full with `cogito-mcp docs/ --full`, or keep a light session and load the graph model
once, when needed:

```python
docs.ask("Who signed it?", deep=True)    # loads the model once; later calls reuse it
```

The code graph comes from tree-sitter and covers about 40 languages (checked on Python,
Kotlin, Swift, TypeScript, Java and Go):

```
w.py defines Wallet          Wallet inherits Base         Wallet contains pay
pay calls post               w.py imports os
```

Each fact points to the line it came from, keeps the case of names (`Pay` the class,
`pay` the method) and goes to Neo4j like any other fact.

On first run the full server downloads its weights from
[Hugging Face](https://huggingface.co/DeliVali/cogito-estella): Meta's M2M-100 418M encoder
(MIT) under a learned pooling, and three decoder heads (Apache-2.0). The graph lives in
`.cogito/graph.json`; add that directory to `.gitignore`.

## Tools

- `ask(question)`: start here. The lines that answer the question within a token budget
  (300 by default), best first. When the scorer doubts its best line the reply says so
  and widens itself once; a corpus that fits the budget is returned whole. For questions
  that chain two facts it searches a second time with the names its best lines bring in.
- `ingest(path_or_text)`: a file, a folder or raw text. Unchanged files are skipped.
- `query(entity)`, `provenance(edge_ids)`, `search(term)`, `entities(prefix)`, `stats()`:
  graph and text lookups for when one `ask` is not enough (full profile).

- `recall(question)`, `remember(text)`, `forget(text)`: with `--memory`
  ([above](#memory-for-any-harness)).

Every tool declares MCP annotations: the readers are read-only and `ingest` never
deletes, which lets clients such as Codex run them unattended; `forget` is marked
destructive.

Server flags: `--full`, `--profile compact|full`, `--ingest PATH`, `--budget`, `--http`,
`--dir`, `--device`, `--no-download`, `--no-vectors`, `--no-gitignore`, `--memory`,
`--memory-dir`.

## Measured

**Long sessions.** One continuous Claude Code conversation per session, three sessions of
13 or 14 questions, 40 in all, over a project of 110 code files (httpx, starlette, h11,
anyio) plus a PDF paper, a Word paper, an Excel sheet and a PowerPoint deck. Questions
cover code lookups, flows across files, documents, tables and slides; answers are judged
against a reference. Tokens are all input tokens of the 40 questions, cache included.

| Agent | Own `Read`/`Grep` only | Estella `ask` only (default budget, 300) |
| :--- | :--- | :--- |
| Opus | 24/40 · 3.24M tokens · $18.34 | **39/40 · 0.99M tokens · $4.97** |
| Haiku | 24/40 · 2.22M tokens · $0.40 | **36/40 · 0.91M tokens · $0.15** |
| Qwen3.5 4B, local | 1/18 (stopped) · 364k tokens per question | **29/40** · 29k per question (budget 600) |

Without Estella, Claude Code could not read the Excel sheet or the slides and read the long
documents only in part; code questions were answered either way. At a 600-token budget
Opus also answered 39/40 for $6.44 and Haiku 37/40 for $0.18; the default is 300 because
it cost 20 to 23 % less for at most one answer.

An agent whose shell opens any format with a script answers these questions on its own;
there `ask` adds its replies to the context and saves no tokens. Estella pays where the
agent cannot read a format, or where reading whole files would fill its context.

**One question per session.** Haiku, `ask` only, 30 questions per set unless noted; the
code set is four libraries Estella was never tuned on.

| Case | Lite | Full |
| :--- | :--- | :--- |
| Research papers (5 papers, 56k tokens) | 29/30 | 29/30 |
| Unseen code (110 files) | 29/30 | 28/30 |
| Code of this repository (40 questions) | 37/40 | 37/40 |
| Wikipedia, two-step questions (HotpotQA, 60 questions) | 50/60 | 51/60 |

With every relevant Wikipedia paragraph pasted into the prompt the same agent answers
53/60: HotpotQA carries some wrong reference answers, so that is the ceiling there. On the
papers Estella read 2.6k input tokens per question against 16.4k for `Read`/`Grep`; on the
unseen code, 3.9k against 8.4k (one identifier finds its line, so `grep` is cheap there).

**Finding the right file in unseen code.** [Semble](https://github.com/MinishLab/semble)
publishes 1,251 questions over 63 repositories in 19 languages, each with the files that
answer it. Share of those files named in a reply of at most N tokens; `bench/code_search.py`
repeats it, with no model:

| | 300 | 500 | 1,000 |
| :--- | ---: | ---: | ---: |
| BM25 over 15-line chunks | 59.2 % | 69.7 % | 80.1 % |
| Estella 0.20.1 | 74.2 % | 80.1 % | 87.5 % |
| **Estella 0.21.0** | **80.1 %** | **86.2 %** | **92.2 %** |
| Semble, as its authors report it | | 82.5 % | 90.8 % |

The last row comes from Semble's own benchmark page and counts tokens a little differently,
so read it as "close", not as a win. The gain over 0.20.1 is in questions that are a symbol's
name (59.1 % to 94.9 % at 500 tokens), from putting the line that defines it first. That rule
was written on half of the repositories; on the other half recall goes from 78.6 % to 85.0 %.

**Remembering a conversation.** [LoCoMo](https://github.com/snap-research/locomo) has ten
conversations of 369 to 689 messages over months, with questions and the messages that
answer them. Share of those messages in a reply of at most N tokens, on the five
conversations the ranking was not fitted on (775 questions; `bench/memory.py`, no model):

| | 300 | 500 | 1,000 | per question |
| :--- | ---: | ---: | ---: | ---: |
| BM25 over messages | 54.2 % | 60.8 % | 66.7 % | 1.2 ms |
| `ask`, each message a document | 56.4 % | 62.4 % | 71.1 % | 30 ms |
| **`Memory.recall`** | **67.7 %** | **74.4 %** | **82.1 %** | **0.7 ms** |

On 48 of those questions picked at random, a model that saw only the 500-token reply gave
the full reference answer to 34, judged by hand. The conversations are about 21,000 tokens
each. The weak spot is a question whose answer is spread over many messages ("what are his
hobbies?"). No embedding model was compared.

**Speed.** On 4 CPU cores, words only, median of five:

| | 0.21.0 | 0.22.0 |
| :--- | ---: | ---: |
| Answer right after an edit, redis (458k lines) | 8.0 s | 0.31 s |
| Answer right after an edit, pydantic (180k lines) | 3.6 s | 0.17 s |
| Next question, redis | 0.53 s | 0.14 s |
| `remember` with 5,800 messages kept | | 0.2 ms |
| `recall` over 5,800 and 53,000 messages | | 1.6 ms, 12 ms |

Most of what is left of a file question is asking git and the disk what changed.

Small local models: on 8 Wikipedia articles and 48 questions per model (Qwen2.5 1.5B and
3B, CPU), sending `context` instead of the whole article kept accuracy within noise
(McNemar p = 0.39 and 0.65) at 3 to 5 times fewer prompt tokens. The 1.5B never calls a
tool, so `context` is its only route.

Graph extraction on prose: Triple F1 0.852 for the default three-head ensemble, on
held-out sentences whose entity and relation combinations never appeared in training.

## Stable API

From 1.0 these follow semantic versioning: removing or renaming any of them needs a
new major version, while additions come in minor versions.

- Python: `Estella(*paths, full=False, budget=300, save_to=None, vectors=None,
  gitignore=True)` with `add`, `ask`,
  `context` and `deep`.
- Commands: `cogito-estella setup|ask|context` and the `cogito-mcp` flags listed under
  Tools.
- MCP: the tools and their parameters, the `context` prompt, and `POST /ask`,
  `POST /context` and `GET /health` under `--http`.

The memory (`Memory`, `--memory` and its tools, routes and commands) is new and joins this
list once it has been through a release.

Everything else (`cogito_estella.mcp.*` internals, the training modules, the index files
under `.cogito/`) can change in any release.

## Python and Neo4j

```python
from cogito_estella.integrations.llamaindex_connector import CogitoGraphExtractor
from cogito_estella.mcp.weights import resolve

w = resolve(None, None)                                  # default weights, downloaded once
ex = CogitoGraphExtractor([str(c) for c in w.checkpoints], str(w.vocab), pool_path=w.pool,
                          threshold=w.operating_point[0], adj_threshold=w.operating_point[1])
ex.extract("The committee approved the new budget.")    # [(subject, relation, object), ...]
```

`to_neo4j` writes triples with their provenance, `extract_with_literals` and
`literals_to_neo4j` keep IDs, hashes and amounts verbatim. Call `ensure_schema(driver)`
once per database before concurrent writers.

## How the graph model works

Each prose head is a 38M-parameter non-autoregressive decoder on a frozen sentence
encoder: the candidate entities in a sentence query its vector, and existence plus a
76-relation adjacency come out in one forward pass. Relations are named from the
sentence's dependency syntax when a pattern is recognized; otherwise the fact keeps its
class label and is listed under `~ class-only, verify with provenance:`. Every edge points
back to its source sentence. Each checkpoint records its encoder and revision, and a
start-up canary stops the server when the encoder does not match.

## Development

```bash
uv sync --all-extras
uv run python -m spacy download en_core_web_sm
uv run pytest tests/
```

CI runs the suite on Python 3.10 to 3.13. Package layout: `mcp/` (store, readers, code
graph, scorers, server), `model/` (decoder heads), `encoders/`, `integrations/`.
`CHANGELOG.md` has the version history.

## License

Apache License 2.0 (see `LICENSE`). M2M-100 is MIT.
