# Changelog

Format: [Keep a Changelog 1.1](https://keepachangelog.com/) · Versioning: [SemVer 2.0.0](https://semver.org/).

## [0.22.0] - 2026-12-23

### Added
- **Memory of past conversations, for any harness.** `Memory(".cogito")` keeps every message in one SQLite file (`remember`, about 0.2 ms) and returns the ones that answer a question, dated, within a token budget (`recall`, about 1 ms); `forget` removes them from the answers and the disk. Over MCP (`--memory`: `recall`, `remember`, `forget`), HTTP (`/remember`, `/recall`, `/forget`), commands, Python, and hooks for Claude Code, Codex and Gemini CLI (`cogito-estella hook`), which need no decision from the model. LoCoMo, five held-out conversations, share of the answering messages in 500 tokens: 74.4 %, against 60.8 % for BM25 and 62.4 % for `ask` with each message as a document.
- `context` (Python, the MCP prompt and `POST /context`) adds what memory holds when it bears on the question.
- `setup --memory`.

### Changed
- **An answer after an edit no longer rebuilds the index.** The words of the whole project were read again after any change: 8.0 s on redis, now 0.31 s; other questions 0.53 → 0.14 s. The replies are the same (101 questions over five repositories, compared as text). With vectors, code lines no longer take a row of the vector matrix.
- After an edit, `.cogito/graph.json` is written at most 1/20 of the time instead of every time.

### Fixed
- **One text over a million characters no longer leaves the whole folder without an index**: spaCy refused it and the indexing stopped there.

## [0.21.0] - 2026-12-23

Not published on its own: it ships with 0.22.0.

### Fixed
- **An edit reaches the next answer.** The index was read once, at startup: an agent that changed `TIMEOUT = 5` to `30` and then asked got `5` back until the server restarted. Every call now compares the files' names, sizes and times first, reads again what changed, adds new files and drops deleted ones. An unchanged tree costs a directory listing; where that takes over half a second it runs for at most a tenth of the time. Files deleted between two sessions also leave the saved index.
- **Two folders with the same file name keep both.** `cogito-mcp api/ web/` with a `README.md` in each kept only the last one. The second is now `web/README.md`.
- **The code graph of the full server is back.** `tree-sitter-language-pack` 2.0 (December 6, 2026) removed `get_parser`, so a fresh `pip install "cogito-estella[full]"` built an empty code graph without a word. The dependency is held under 2 and a package that cannot be used is named on stderr.

### Added
- **The definition comes first.** When the question is or contains a code name (`AsyncClient`, `Rack::Response`, `max_retries`), the lines that define it lead the reply. Semble's 1,251 public questions over 63 repositories, share of the right files in the reply against 0.20.1: 300 tokens 74.2 % to 80.1 %, 500 tokens 80.1 % to 86.2 %, 1,000 tokens 87.5 % to 92.2 %. Questions that are a symbol's name: 59.1 % to 94.9 % at 500. On the half of the repositories not looked at while writing it: 78.6 % to 85.0 %. `bench/code_search.py` repeats the measure.
- **Line numbers on code lines** (`247: DEFAULT_LIMITS = ...`), so an agent can open or edit the place. They cost 1.1 points of the same measure at 500 tokens and 3.2 at 300, included in the figures above.
- **`.gitignore` is respected**, so `secrets.json` or generated code no longer reach a reply. A folder named on purpose is indexed even when it is ignored; `--no-gitignore` and `Estella(..., gitignore=False)` turn it off. A folder walk no longer enters `node_modules` at all.
- `server.json` and the `mcp-name` mark for the official MCP Registry.

### Changed
- **PDF works in the base install.** `pip install cogito-estella` and `uvx cogito-estella` skipped every PDF unless the `[pdf]` extra was named; `pypdf` is now a base dependency and the extra stays as an empty alias.
- The README says when Estella does not help: a strong model with a shell answered the same 12 questions right with and without it, for the same tokens.

## [0.20.1] - 2026-10-15

### Fixed
- **Replies ranked by vectors carry a confidence again.** With vectors on, a question whose words found nothing was answered by the vectors alone with no `p=` and no "Low confidence" line, so a caller that escalates on low confidence (Cogito's recall ladder) took nearby passages as an answer. The confidence is now the words' own `p`, as without vectors; when the words find nothing the reply keeps the vector passages but stays under the low mark (the vector model's calibrated p, capped at 0.29), and no material when no passage is alike at all. A passage on the topic is not an answer: on a privacy page, "default port of the metrics server?" (not there) scored cosine 0.85 against the page. Low replies widen to 600 tokens, so questions in another language find more: XQuAD Spanish over English 95.7 % → 96.6 %, Chinese over English 87.8 → 95.1, English over Chinese 65.0 → 84.5, at 350-540 tokens a reply; same language unchanged (English 97.8, Spanish 95.5, Arabic 82.1, Chinese 79.2, Thai 63.4).
- Indexing with vectors runs at about 3,400 English tokens/s on 4 cores; the 1,300 given in 0.20.0 was measured beside another job.

## [0.20.0] - 2026-10-15

### Added
- **Full ingest 1.7x faster, same graph.** The encoder ran twice over each sentence, once for the graph heads and once for the retrieval vector; the second pass now reuses the first (identical vectors and facts: 119 of 119 on 30 XQuAD paragraphs, 132 → 220 tokens/s on 4 CPU cores). An int8 encoder was 1.5x faster again but changed a fifth of the facts, so it does not ship without a graph-quality measure.
- **Questions across languages.** The lite index keeps a multilingual-e5-small vector beside each sentence, run with ONNX Runtime (no torch) and quantized to int8 on first use (118 MB, fetched once); `ask` takes the learned lexical order and the vector order in turns, and the vector order alone when under half of the question's words occur in the corpus. XQuAD, 1,190 questions per pair, 300-token replies, words only → with vectors: Spanish questions over English text 43 % → 95.7 %, Chinese over English 14 % → 87.8 %, English over Chinese 15 % → 65.0 %; same language English 95.2 → 97.8, Spanish 92.0 → 95.5, Arabic 71.9 → 82.2, Chinese 76.8 → 78.7 (p < 0.02 each), Thai 62.9 → 63.4 (p = 0.69). Vectors alone lost Thai (52.4 %) and a rank fusion lost across languages (Spanish over English 72 %), so neither ships. The full server's own encoder, ranking alone, reaches 65 % (Spanish over English) and 82 % (English) on the same questions. Indexing costs about ten times the words-only index (~1,300 tokens/s on 4 cores); a question ~60 ms. Unreachable model or missing package: the plain lite index, one line on stderr. `--no-vectors`, `Estella(vectors=False)` or `COGITO_VECTORS=0` turn it off. An index written before gets its vectors at the next ingest of each unchanged file. Base install adds onnxruntime, onnx, tokenizers and huggingface-hub (~95 MB).
- **Stable API.** The README lists what 1.0 keeps under semantic versioning (the `Estella` class with `vectors`, the `cogito-estella` and `cogito-mcp` commands, the MCP tools, prompt and HTTP routes); `tests/test_public_api.py` fails if one of them changes.
- **Any language in `ask`.** Text that is not ASCII is split into Unicode words of any script (vowel signs stay in their word), each also indexed by a 4-character prefix that stands in for a stem, and scripts written without spaces (Chinese, Japanese, Thai, ...) as overlapping character pairs; ASCII text keeps the original tokens. A lite sentence over 150 tokens is cut into pieces of about 80 tokens, at spaces or between characters, counted in tokens because a Thai or Chinese character costs several times an English one. XQuAD (the same 1,190 questions in 11 languages), answer in the compact reply at the 300-token default, against 0.19.4: English 95.0 % → 94.9 % (p = 1); Spanish 89.3 → 92.1, German 83.8 → 87.3, Turkish 82.5 → 87.9, Vietnamese 71.2 → 89.7, Russian 13.7 → 85.2, Greek 17.1 → 72.5, Arabic 9.0 → 71.9, Hindi 9.5 → 74.4, Chinese 12.0 → 76.6, Thai 0 → 62.7 (each p < 0.001). English SQuAD: 1,070 → 1,071 lite, 1,071 → 1,071 full (p = 1). Folding accents was measured and dropped (it cost Vietnamese and Greek answers); the prefix length was chosen on XQuAD itself (4 against 5 and 6).
- CI installs the base package (no torch, no spaCy model) on Linux, macOS and Windows with Python 3.10 and 3.13 and runs the lite tests and a real server answering over MCP.

### Fixed
- `setup` on Windows: rewriting the Codex entry kept the backslashes of a Windows path as TOML escapes, leaving an invalid file; the Claude Desktop path derives from the given home, so tests never touch the real config.

## [0.19.4] - 2026-10-15

### Changed
- **`ask` returns 300 tokens by default instead of 600** (`--budget`, `Estella(budget=)`); a doubtful reply still widens itself to 600. Long Claude Code sessions, 40 questions over code, PDF, Word, Excel and PowerPoint: Opus 39/40 at both budgets, $6.44 → $4.97; Haiku 37/40 → 36/40, $0.18 → $0.15. With the agent's own `Read`/`Grep` instead: 24/40 for both, $18.34 and $0.40. Tried and dropped: trimming replies by the scorer's confidence (even at `p ≥ 0.9` it cut the answer line in 15 to 25 % of cases) and not resending lines already sent in a session (11 % of reply tokens).
- **Code lines in a compact reply are grouped under their file**, once, in file order. The repeated `[file]` tag was 40 % of a code reply; the room it frees holds more lines. Unseen code (30 questions): answers in the reply 19 instead of 18 at 600 tokens, 14 instead of 11 at 250; this repository's code reaches at 400 tokens what it reached at 600. With the agent: 29/30 either way, 3,905 input tokens per question instead of 4,310, against 8,413 for the agent's own `Read`/`Grep`.

## [0.19.3] - 2026-10-15

### Removed
- `quickstart.py`, `tools/demo_observability.py` and the demo GIFs: they loaded the SONAR encoder and v0.7.0 weights that are no longer distributed. The README no longer documents the SONAR encoder.

### Added
- **Any text file is indexed, not only txt/md/html/pdf**: code, config, `Dockerfile`, YAML, JSON... A file is binary when its first 8 KiB hold a NUL byte or invalid UTF-8 (the test git uses), whatever its name. A directory walk skips hidden entries (`.git`, `.env`, `.venv`; `.github`, `.gitlab`, `.circleci`, `.devcontainer` are kept), `node_modules`, `__pycache__`, `venv`, `dist`, `build`, `target` and files over 2 MB.
- **Office and other document formats, with no new dependency**: Word (`.docx`), PowerPoint (`.pptx`), Excel (`.xlsx`, one line per row), OpenDocument (`.odt`, `.odp`, `.ods`), EPUB (in spine order), RTF, email (`.eml`: subject, sender, date and body) and Jupyter notebooks (`.ipynb`: the cells). Read with the standard library; one archive member over 50 MB is refused. A legacy `.doc` reports "save it as .docx" instead of being skipped. Checked on files written by python-docx, python-pptx, openpyxl, odfpy and ebooklib: each was read and answered its question (8/8).
- **Mobile and build files**: Kotlin, Java, Swift, Objective-C, Dart, Gradle (`.kts`), Android manifests and layouts, `Info.plist`, `.xcconfig`, `pubspec.yaml`; extensionless `Podfile`, `Fastfile`, `Appfile`, `Cartfile`, `BUILD`, `WORKSPACE`... are read as code. A code line is also found by the words of its identifiers (`timeoutSeconds` by "timeout"): 34/40 code questions answered in the reply (32 before), 37/40 at 1200 tokens; 10/10 on an Android + iOS + Flutter sample.
- **The full server builds a code graph by syntax**: `defines`, `contains`, `calls`, `imports`, `inherits`, each on the line it comes from, for 40 languages through tree-sitter (`[full]` extra; checked on Python, Kotlin, Swift, TypeScript, Java and Go). The prose heads are no longer run on code: on 30 questions about unseen code (httpx, starlette, h11, anyio) they cut the agent's accuracy to 22/30; with code ranked like the lite index and the syntax graph beside it, 28/30 (lite: 29/30). Syntax facts are exact (no `class-only` divider), keep the case of names (`Pay` the class, `pay` the method; lookups stay case-insensitive), go to Neo4j like any fact, and do not boost the ranking of `ask`.
- **`ask` searches twice for two-step questions**: the names its two best prose lines bring in are asked again and both replies interleave within the first one's size. On 200 HotpotQA questions not used to design it, the answer reaches the reply 149 times instead of 136; papers 209 instead of 210 of 250; code keeps one search (a second one cost 2 of 30).
- **Code and config are split by line**, prose by sentence: a sentence splitter read a whole source file as one sentence. A code line also matches on its file path ("which port does the Dockerfile expose?"). On 10 questions about this repository's own code, CI and Dockerfile the answer reached the reply 9 times, against 6 without the path words; the 10 questions were also used to choose between file name (8) and path (9).

## [0.19.2] - 2026-10-14

### Added
- **`setup` pre-approves the read-only tools** where the client has a key for it, so `ask` runs without a confirmation prompt: `autoApprove` (Kiro) and `alwaysAllow` (Cline, Roo Code) list `ask`, `query`, `provenance`, `search`, `entities`, `stats`, never `ingest`; Gemini CLI and Qwen Code take `trust: true` for the server. Clients that keep approval in their own UI (Claude Code, Cursor, VS Code, Zed, Copilot CLI) still ask once.
- **`cogito-estella setup` registers eight more clients:** Kiro (`.kiro/settings/mcp.json`), Antigravity (`~/.gemini/config/mcp_config.json`, or `~/.gemini/antigravity/mcp_config.json` on an older install), Cline (VS Code global storage), Roo Code (`.roo/mcp.json`), Zed (`context_servers` in `~/.config/zed/settings.json`; a settings file with comments is left alone), GitHub Copilot CLI (`~/.copilot/mcp-config.json`, `type: local`), Qwen Code (`.qwen/settings.json`) and Amazon Q (`~/.aws/amazonq/mcp.json`). Paths from each client's documentation; tested against a simulated home, not inside each client. LM Studio and Trae are left to `--print` until their paths are confirmed.
- **Tools declare MCP annotations**: `ask`, `query`, `provenance`, `search`, `entities` and `stats` are read-only, `ingest` is non-destructive. Codex in non-interactive mode refused `ask` for lack of approval; with the annotation it ran it and answered 3 of 3 questions through the entry `setup` wrote.

## [0.19.1] - 2026-10-14

### Added
- **npm publishing from GitHub.** `.github/workflows/publish-npm.yml` publishes `npm/` when a release is published (or on demand), after checking that its version equals `pyproject.toml`'s; it reads the `NPM_TOKEN` repository secret and signs the package with provenance.

### Changed
- **`ask` pulls up the sentence after each of its two best hits.** An answer often sits in the next sentence, which opens with a pronoun and shares no word with the question ("This model will be referred to as smaLlama."). The successor is scored at 0.9 of its predecessor, inside the same budget. On the 250 questions over the five papers the answer reached the reply 208 times instead of 203 (6 gained, 1 lost; 99/125 to 102/125 and 104/125 to 106/125 on the two halves); on 200 HotpotQA questions that were not used to choose the rule, over 1,972 paragraphs (about 270k tokens), 140 instead of 135 (6 gained, 1 lost, p = 0.125). Tokens per reply unchanged (594).
- **The splitter keeps a citation or abbreviation in one sentence** (`et al.`, `e.g.`, `i.e.`, `Fig.`, `Eq.`, `Tab.`, `Sec.`, `cf.`, `vs.`, `No.`): "...a small Llama [Touvron et al., 2023]..." was cut in two. On the five papers 206 instead of 203 answers reached the reply; on HotpotQA it changes nothing (no citations).

## [0.19.0] - 2026-10-14

### Added
- **`--http [HOST:]PORT`**: the same server over HTTP for harnesses that cannot spawn a process, in any language: MCP (streamable HTTP) at `/mcp`, plus `POST /ask` and `POST /context` (`{"question": "..."}` in, text out) and `GET /health`. Replies are the tools' own; a test asserts they are equal. It binds to 127.0.0.1 by default and warns on any other address (no authentication).
- **`npx -y cogito-estella docs/`**: an npm launcher (`npm/`, 20 lines, no dependencies) that runs the Python package through `uvx`, or a `cogito-estella` already on PATH, passes arguments and the exit code through, and says how to install `uv` when neither exists. For Node and TypeScript apps and for MCP configs written in `npx` form.
- **Lite and full in one session, without a restart.** `Estella.ask(q, deep=True)` / `ask(..., deep=True)` (full profile) loads the graph model on first use, adds facts and encoder embeddings to every lite document from its stored sentences, and keeps the model resident: a project that mixes both pays one load, never an unload/reload. Without the `[full]` extra it answers with the install hint and keeps serving lite.
- **`cogito-estella setup`**: registers the server with the agents found on this machine (Claude Code, Claude Desktop, Cursor, VS Code, Windsurf, Gemini CLI, Codex, opencode; one table row per client), with absolute paths, a preview, approval before writing and a backup of every file it changes; a file that is not plain JSON is left alone. `--print` gives the entry for any other MCP client, and `cogito-estella ask|context PATH "question"` prints the reply for a harness in any language. A test launches the entry setup writes and gets an answer over MCP.
- **One-line start.** `pip install cogito-estella` no longer pulls torch: the base install (about 300 MB) runs the lite server; the graph model moves to the `[full]` extra (`[mcp]` stays as its alias). `cogito-mcp docs/` (or `uvx cogito-estella docs/`) indexes the folder and serves the small-session setup (`--lite --profile compact`; `--full` for the graph model). `from cogito_estella import Estella; Estella("docs/").context(question)` gives any Python harness the question with its passages, no MCP needed. Python 3.10–3.13 (was 3.12 only); verified on all four in clean environments without torch. Importing the server no longer loads torch (7 s to 0.3 s), and a missing package names the exact install command.
- **The lite index needs no spaCy model**: it splits sentences with spaCy's rule-based sentencizer. On the 1,140 SQuAD questions the same answers reach `ask` as with `en_core_web_sm` (96.2 % both, McNemar p = 1), indexing 15× faster; the model download failed in environments without pip.

## [0.18.0] - 2026-10-14

### Added
- **`--lite`: a cold session without the graph model.** Sentences are indexed with spaCy alone (`TextOnlyExtractor`); no encoder or decoder head is loaded or downloaded, and `ask` keeps its learned ranking. Cold session on CPU (fresh index, first answer, compact replies): over this repository's README (2.1k tokens) 3.8 s and 624 MB against 29.3 s and 2.6 GB, with the exact answer in the reply for 9 of 10 questions against 8; over README + CHANGELOG (9.4k) 4.3 s against 67.6 s, 21 of 22 against 20. On 8 SQuAD v1.1 articles (1,140 human-written questions, one fresh session each) the full server keeps a small, significant edge: 96.8 % against 96.2 % of answers in the reply (McNemar p = 0.016), for 15× the indexing time (479 s against 31 s) and 4× the memory. Documents indexed this way are marked and re-extracted by the next full ingest instead of reading as `unchanged`.
- **Section paths for markdown.** Every sentence keeps the heading path it sits under (a lone level-1 title and fenced code are skipped), stored in the document entry and named on compact lines (`[CHANGELOG.md § 0.9.0 - 2026-09-01] …`, `SECTION_DEPTH` levels, trimmed at render time). On the 22 questions above it brings the answer to "in which version was networkx added" into the reply (20 of 22 present, 19 without) at the same token cost. Documents indexed before this get their paths on re-ingest, from the stored offsets, without a new extraction.
- **`--profile compact`: the server for models with little context.** `ask(question)` is the only tool (`ingest` is added when nothing was indexed at startup), its description names the indexed files, and its reply is one `[file] passage` line per sentence under a single plain-language line that warns when the learned scorer doubts its best passage (`p < 0.3`). The escalation the README measured ("ask again at 1200 when p < 0.3") runs inside the same call instead of being a policy the model must follow, and a corpus that fits the budget is returned whole. Tool definitions cost 96 tokens per model turn instead of 961 for the full surface (`stats` now reports `tool_definitions_tokens`). The full profile stays the default and is unchanged.
- **`--ingest PATH`** (repeatable) indexes documents at startup, in a background thread, so the model never has to call `ingest`; `ask`, `query`, `provenance`, `search` and `entities` wait for it (60 s, then say so) instead of answering from a half-built index, and a failed indexing is reported rather than served as an empty graph. **`--budget`** sets the default budget of one reply.
- **`context` MCP prompt: push instead of pull.** The client (or the user) invokes it with the question and gets the question preceded by the compact `ask` reply, to send as the user message; the model never has to decide to call anything, and prompts are not part of the per-turn tool definitions. Available in both profiles.
- Measured on CPU with Qwen2.5-Instruct 1.5B and 3B (Q4_K_M, temperature 0), 22 answerable and 2 unanswerable questions over this repository's README and CHANGELOG, native list/read/grep tools in every branch, one run each: with the full surface the 3B never called `ask` and answered 12 of 24 with a wrong fact; with `--profile compact` it called `ask` in 17 of 24 and answered 11 of 22 right with one wrong; the 1.5B calls no tool under any prompt and answers 0–1 of 22 in every pull branch, but 13 of 22 when the client pushes the `context` prompt. A first compact description ("call it before opening any of them") drew `ask` in 10 of 24: the 3B split its calls with `grep` and fed every search the whole question as a pattern; the description now says that `ask` finds the lines even when the wording differs, which an exact text search does not.
- **`ask` commits to a fact it already found, and refuses to substitute a nearby one.** A real-agent probe on the 44 questions the learned scorer itself flagged as low-confidence (`p<0.3`) found two opposite failure patterns hiding behind the same low `p=`: the agent sometimes named the exact fact in its own reasoning and then answered NOT FOUND anyway (over-caution), and sometimes answered confidently with a *different*, nearby fact instead of the one asked (over-confidence). A single instruction can't fix both — "trust what you found" helps the first and worsens the second. `ask`'s description now says both halves: state the fact once `query`/`provenance`/`search` name it explicitly, but answer NOT FOUND rather than substitute something merely related. Measured on the same 12 real-agent failures (Bq branch, Haiku, `.cogito16`): 5/12 became correct, 1 became a safer failure (a wrong confident answer turned into an honest NOT FOUND), 1 became a worse one (a clean NOT FOUND turned into a wrong guess on a fact the graph does not have), 5 unchanged. Net gain, not a clean win — the trade documented in `experiments/exp062_permissive_modalities/confidence_probe{,_retest}/`.
- **`search` matches every word of the query, not the whole phrase as one substring.** The same probe caught it directly: an agent's own multi-word search ("strided baseline") returned nothing while its single-word retry of the same idea ("strided") found real sentences — the source text almost never repeats a natural-language phrase verbatim. `search` now requires each word of `term` to occur somewhere in the sentence, in any order.

### Fixed
- **`--ingest` on a fresh index could hang the server.** Startup indexing ran in a thread begun before the stdio transport claimed stdout, and the store points `sys.stdout` at stderr around model loads; when the claim fell in that window the SDK served the protocol on stderr and the client never saw the handshake (3 of 3 cold sessions hung in a reproduction). The server now opens the transport first and starts indexing after the claim (`serve_stdio`), or at the first tool call on an SDK without the hook. A test drives a real cold `--lite` server over stdio.
- Compact lines drop a leading heading their tag already names (spaCy keeps `## Setup` inside the first sentence under it).

## [0.17.0] - 2026-09-13

### Added
- **Confidence in the `ask` header** (`p=`): the learned scorer's own probability for the best sentence it found, reported before the scorer name so that field stays last. The ranking uses reciprocal rank, whose top is 1.0 for every question, so the likelihood was being discarded at the point a caller needs it. Measured over the 50 benchmark questions: median 0.64 where the answer was right, 0.46 where the agent abstained; a floor at 0.30 flags 5 of the 11 failures and 1 of the 39 correct replies. `p=` is absent for the lexical and dense scorers, whose numbers are an order and not a likelihood.
- **Three more heads ported to the permissive encoder, each beating its SONAR original.** All three are standalone assets (like their SONAR predecessors, they are not part of the `cogito-mcp` server or `CogitoGraphExtractor`'s default path) and change nothing about the default `ask`/`ingest` flow.
  - **Candidates** (`cogito-prose-candidates-m2mpool{,-s2,-s3,-s4,-s5}.safetensors`, `vocab-candidates-m2mpool.json`): the same `CandidateGraphDecoder` architecture as the default ontology ensemble, retrained on the 60 raw-verb relation vocabulary and warm-started from the m2m100-pool trunk. 5-model ensemble, virgin-slice validated: Triple F1 **0.878** vs 0.827 for the SONAR original. Load with `CogitoGraphExtractor` unchanged (`threshold=0.1, adj_threshold=0.6`).
  - **Tool-calls** (`cogito-toolcalls-m2mpool.safetensors`): the production `GraphDecoder` preset (K=24, d=448, V=8192, R=48) retrained on m2m100-pool embeddings of the same synthetic corpus. Held-out Triple F1 **1.000**, matching the SONAR original (the task is exact-by-construction).
  - **Code** (`cogito-code-lora-m2mpool.safetensors`, `vocab-code-lora-m2mpool.json`): a frozen M2M-100 encoder is not enough for this task (a from-scratch attempt plateaued at 0.38 while training loss overfit to zero) — the encoder itself needed adapting, the same lever that carried SONAR's code head from 0.652 to 0.777. LoRA (r=32, α=64, dropout 0.1) on `q_proj/k_proj/v_proj/out_proj/fc1/fc2` across all 12 encoder layers, jointly fine-tuned with the pooling head and a fresh trunk+decoder, 6,000 optimizer steps at virtual batch 504 (matching the SONAR recipe's view count). Held-out Triple F1 **0.979** vs 0.777 for the SONAR+LoRA original — and unlike that original, this LoRA sits on an MIT encoder, not a CC-BY-NC one, so it carries no non-commercial term. Reference loader: `experiments/exp060_release_m2mpool/load_code_lora.py` (not imported by `cogito_estella`; copy it into your own pipeline).

## [0.16.0] - 2026-09-11

### Added
- **`m2m100-pool` is the default encoder** (`DEFAULT_ENCODER`): Meta's frozen M2M-100 418M encoder (MIT, revision `55c2e61b`) under the learned attention pooling trained here. The default `cogito-mcp` path carries no non-commercial term; SONAR moves to the `[sonar]` extra (non-commercial, CC-BY-NC 4.0 at runtime). Ontology ensemble ×3 retrained in the pooled space: held-out Triple F1 0.852 on its own virgin slice (the SONAR ensemble: 0.796 on its own), and 0.819 vs 0.730 for the SONAR ensemble on 5,000 rows held out under both protocols (1.12×).
- **`cogito_estella.encoders`**: one `TextEncoder` contract (`encode(texts, lang, batch_size, normalize)`) behind a registry — `sonar`, `m2m100-pool` (frozen M2M-100 418M + `AttnPool`, 128-token window) and an experimental `bge-m3` adapter without published weights. Checkpoints carry `encoder`, `encoder_revision`, `dim`, `normalize`, `vocab_sha256` and `pool_sha256`; a mixed ensemble or a checkpoint decoded in another encoder's space is refused, and a cosine canary (`encoders/canary.json`) checks the loaded encoder at startup. `--encoder` and `COGITO_ENCODER` select the encoder; a value that disagrees with the checkpoints stops the load.
- **Encoder-aware weight resolution** (`cogito_estella.mcp.weights`): `ENCODER_ASSETS` maps each encoder to its published checkpoints, vocabulary, pooling weights and repository subfolder, overridable by the manifest `encoders.json` in the Hugging Face repository. Of the manifest, the files, the subfolder and the operating point govern resolution; `revision`, `dim`, `normalize` and `licence` are descriptive, the binding contract travelling in the checkpoint sidecars. `resolve(...) -> ResolvedWeights(checkpoints, vocab, pool, encoder, operating_point)`; explicit paths still win and must all exist. Explicit paths given without `--encoder` leave `encoder` unset — the checkpoints decide the space, and the server names it once the extractor has resolved it rather than announcing the process default. The published operating point reaches the extractor as its decode thresholds; an absent manifest falls back to the built-in table, a corrupt one (or one whose operating point is not a pair of numbers) is a defect.
- **safetensors release format**: checkpoints and pooling ship as `.safetensors` with their contract (encoder, encoder revision, dim, normalize, vocab and pool sha256, F1, step) in a JSON sidecar and in the file header; both loaders still read `.pt`. Round-trip verified bit-exact (max weight deviation 0, max logit deviation 0 on three fixture embeddings) and end to end (identical triples through the real encoder).
- **Per-encoder operating point** (`ENSEMBLE_OPERATING_POINT`): the extractor's ensemble thresholds follow the encoder that was swept — (0.1, 0.8) for both published ensembles, each from its own sweep — instead of one hard-coded pair. A single model keeps (0.15, 0.15).
- `--pool` and the resolved pooling weights are threaded from the server to the encoder; the startup line names the graph and, as soon as it is settled, the encoder and its revision.
- **Learned relevance scorer for `ask`** (`cogito_estella.mcp.rerank`): twelve scale-free features per question–sentence pair (lexical score and rank, BM25, query token and bigram coverage, entity hits, provenance, encoder cosine and its absence, length, position, numeric match) under an L2 logistic model, trained without LLM tokens from the benchmark questions' evidence sentences and shipped as `rerank_weights.json` (`COGITO_RERANK_WEIGHTS` points at another file). It re-orders the lexical shortlist (`ASK_CANDIDATES`); leave-one-paper-out recall at the 600-token budget 0.869 vs 0.770 for plain IDF, fitted and measured on the released encoder's graph, so `learned` is the default (`DEFAULT_SCORER`); `COGITO_ASK_SCORER` selects `lexical`, `dense` or `learned` for a server and is read once at startup, an unreadable value stops the server. Missing or unusable weights fall back to lexical with a header note.

### Changed
- `ask(question, budget, use_dense=False, use_sonar=False)`: the encoder-cosine ranking is named `dense` (`ASK_SCORERS = ("lexical", "dense", "learned")`); `sonar` stays accepted as an alias of `dense` and `use_sonar` as an alias of `use_dense`. Header notes read `scorer=dense`, `scorer=lexical (dense unavailable)`.
- `[mcp]` extra: `transformers>=4.57,<5`, `sentencepiece` and `safetensors` replace `sonar-space`/`wtpsplit`, which stay in `[sonar]`.
- Checkpoints without encoder metadata are resolved as SONAR at the extractor boundary, whatever the process default is; an explicit `--encoder` or `COGITO_ENCODER` that disagrees still stops the load.

### Fixed
- The shipped canary reference for `m2m100-pool` was baselined on the exp058 probe pooling, not the released exp059 pooling (cosine deviation 0.0704 > tolerance 0.02): the startup canary would have refused the released weights. Re-baselined on the pooling file that ships, `pool.safetensors` (`pool:abb6bbade64b`), so the reference names the published artefact rather than the `.pt` it was converted from — the same restamping applies to the checkpoint sidecars' `pool_sha256` and to the manifest revision, with the training-time digests kept under `source_*` keys.

## [0.15.0] - 2026-09-09

### Added
- **`ask(question, budget=600, use_sonar=False)`**: one call from a question to the material that answers it — the graph facts of the entities recognized in the question (exact hits, rarest first, 1 hop), then a `--` line, then the ranked source sentences, all within `budget` tokens (clamped to 100-4000; 40 % facts / 60 % sentences, line-granular truncation). Charged to the ledger like every other tool. Lexical IDF is the primary ranking engine; `use_sonar=True` is an opt-in toggle.
- **Sentence scorers** (`cogito_estella.mcp.rank`): `LexicalScorer` (idf overlap normalized to [0, 1]) and `SonarScorer` (cosine mapped to [0, 1]), both with a provenance bonus for the sentences that back the retrieved facts. The two scales are never merged row by row: embedded sentences rank above lexical ones and are dropped below a cosine floor, so `ask` can still answer `no material`; a partially embedded corpus is reported in the header as `scorer=sonar (3/5 docs)`. SONAR is a toggle, not a blend: it ranks only when `use_sonar=True` and falls back to lexical with a note when the graph has no embeddings.
- **Sentence embeddings at ingest**: `CogitoGraphExtractor.encode_batch(texts)` (float16, L2-normalized) feeds a per-document embedding block stored in the sidecar `<graph>.emb.npz` (atomic write, tolerated when missing or unreadable); `stats` reports `embedded_docs=<n>/<docs>`. Documents ingested without an encoder are ranked lexically.

### Changed
- Server instructions make `ask` the routing gate: `query`, `provenance` and `search` are for going deeper.

## [0.14.0] - 2026-09-08

### Added
- **MCP server** (`cogito_estella.mcp`, console script `cogito-mcp`, extra `[mcp]`): six tools (`ingest`, `query`, `provenance`, `search`, `entities`, `stats`) over a per-project graph persisted in `<dir>/graph.json`; documents deduplicated by content hash and replaced when they change; `query` separates syntax-derived facts from class-only facts with a divider so agents know what to verify.
- Readers for `.txt`, `.md`, arXiv/LaTeXML `.html` and directories; `.pdf` via extra `[pdf]`.
- Default weights resolved from Hugging Face (`cogito-prose-ontology*.pt`, `vocab-onto.json`) with `--checkpoint`/`--vocab` overrides and `--no-download`.
- Persistence is thread-safe (`GraphStore` serializes ingestion and save/load behind a lock) and reads/writes `graph.json` as UTF-8; a malformed graph file (non-dict sections, a broken edge) is recovered atomically instead of half-loading; `raw_tokens` is derived from the currently stored documents so a replaced document is never double-counted.

### Changed
- `CogitoGraphExtractor.extract_batch_with_provenance(texts, doc_offsets)`: batched provenance records (one encoder call per batch); `extract_with_provenance` shares the same lexicalization helper; `doc_offsets`, when given, must align with `texts`.

## [0.13.0] - 2026-09-07

### Added
- **Relation lexicalizer** (`cogito_estella.relation_lexicalizer`): edge labels read from the dependency path between the two entity spans (passive agent inversion, verb+preposition, copula `is_a`, nominal prepositions, compounds, `not_` negation, verb particles). `extract_with_provenance` now returns `r_lex`/`r_class`/`pattern`/`swapped`; the 76-class label is kept in `r_class`. Measured on 4 ingested papers: lexical coverage 0.334 of head-proposed edges (503/1504); blind fidelity rate class 0.11 / lexicalized (A) 0.96 / phrase-span control (B) 0.61 (n=100); token cost +1.45% per fact.

### Changed
- `extract_with_provenance` now sets `r` to `r_lex or r_class` (the lexical label when syntax yields one, else the 76-class label); when syntax reverses the head's pair order, `s`/`o` and `s_span`/`o_span` are exchanged and `swapped` is `True`. Consumers that need the canonical 76-class label read `r_class`.

## [0.12.0] - 2026-09-02

### Added
- **`ensure_schema(driver)`**: idempotent uniqueness constraints (Entity.name; Literal value+kind). Concurrent `MERGE` ingestion measurably races and duplicates nodes without them; deterministic with them. Migration note: deduplicate pre-existing databases before constraining.
- **Explain mode**: `extract(..., return_scores=True)` returns per-candidate existence probabilities and per-edge confidences; force-top1 floor edges are flagged with their low confidence visible.

## [0.11.0] - 2026-09-02

### Added
- **Dynamic literal detection**: `uuid` pattern plus an entropy-based `token` detector — any opaque high-entropy string (nanoid, JWT, base64 ciphertext, API keys) is caught by its Shannon-entropy signature without per-format patterns. High-entropy tokens are stored as sha256 fingerprints by default (queryable, irrecoverable — they are often secrets); `redact_sensitive=False` opts into verbatim. `extra_patterns` lets callers register domain formats (invoices, SKUs) with top precedence.

## [0.10.0] - 2026-09-01

### Added
- **Exact-literal channel** in the connector: deterministic verbatim detection of phones, emails, URLs, hashes, IDs, and precise numbers in the source text (`extract_literals`, `extract_with_literals`, `literals_to_neo4j`). Literals never enter the semantic space — they are stored verbatim as `(:Literal)` nodes linked to the sentence's entities with per-edge provenance, and recover character-exact by query. Closes the "continuous latent spaces lose exact strings" concern at the modeling level: meaning travels through embeddings; exact strings travel through copy.

## [0.9.0] - 2026-09-01

### Added
- **`GraphSummarizer`** (`graph_summary`): GraphRAG-style global sensemaking over extracted triples at ~155x fewer LLM tokens (validated novel-scale). Deterministic pipeline: PPMI edge weighting (chance-level co-occurrence self-suppresses, no stoplists), Louvain communities, scale-free cohesion gating, salience-ranked evidence (frequency x PMI — keeps protagonists, drops generic hubs and rare trivia), and entity-level grounding verification with automatic rejection. The summarizer LLM is caller-injected (`llm_fn`), model-agnostic.
- `networkx` added to core dependencies (pure Python).

## [0.8.1] - 2026-09-01

### Added
- CI workflow (test + wheel build) and PyPI trusted-publishing release workflow. First version distributed on PyPI.

### Changed
- sonar-stack tests skip cleanly on core-only installs.

## [0.8.0] - 2026-09-01

### Added
- `CogitoGraphExtractor` (LlamaIndex/LangChain-ready graph connector): single-checkpoint and 5-checkpoint prob-averaged ensemble modes with the validated operating points as defaults (single 0.15/0.15; ensemble 0.1/0.8 + force-top1); spaCy candidate scan with naive fallback; one-encoder-call `extract_batch`; Cypher MERGE mapping with per-edge provenance (`[graph]` extra). Cross-lingual extraction verified (Spanish input, English entity vocabulary).
- Standalone tool-call observability demo (`tools/demo_observability.py`): raw async stream -> verbatim JSON triples, split encoder/decoder timings.

### Changed
- Lean packaging: core runtime is torch+numpy; SONAR, corpus tooling, and the neo4j driver move to `[sonar]`/`[data]`/`[graph]` extras.

## [0.7.0] - 2026-09-01

Consolidates 0.5.0 → 0.7.0: modality champions across tool-calls, code, and prose; the entity-conditioned decoder; validated ensemble recipes.

### Added
- **`CandidateGraphDecoder`** (entity-conditioned prose head): caller-supplied candidates as cross-attention queries over learned concept views; output space restricted by construction, elastic COO adjacency, low-rank bilinear relations (rank 64), calibrated decode with force-top1 recall floor. End-to-end prose triple F1 **0.827** as a 5-seed ensemble, validated on a never-touched held-out slice (119,911-sample pool, selection and validation slices fully separated).
- **Deep trunk** for `GraphDecoder` (`trunk_layers`/`trunk_dim`): GELU+LayerNorm MLP before slot projection — the safe capacity axis under a frozen encoder. Open-vocab prose 0.192 → 0.592 across the width/depth/data ladder, overfit-free.
- **Open-vocab prose stack**: 3-seed ensemble with a trained self-proposal cascade as empty-decode fallback → F1 **0.6514** (virgin-slice validated; up from 0.5922 single-model).
- **LoRA-adapted SONAR for code** (r=32, α=64, manual injection into fairseq2 sharded layers): code→graph 0.652 → **0.781** with the fixed-threshold decode sweep; low-rank adaptation shown to act as protective regularization (full-rank unfreeze degrades to 0.633).
- `noise_floor_threshold` adjacency decoding: sparsity-prior quantile threshold, dominates variance-based Otsu on sparse graphs (8/8 vs 3/8 stress scenarios); `decode_triples(adj_threshold=...)` strategy selector.
- Script-safety gate for digit spacing (`SPACING_UNSAFE_LANGS`) and roofline/bandwidth accounting in `compute` (arithmetic intensity, crossover batch, encoder-toll and copy-ceiling analyses).

### Changed
- README rewritten: per-modality benchmark table with split protocol, measured latency/compute footprint per configuration, production integration patterns.
- Unit-test suite grown to **113 tests** (trunk, candidate decoder, decode strategies, audit additions).

### Findings (negative results, documented)
- Specialized losses (Focal, AST reward) and hybrid encoder unfreezing degrade code F1; BCE + LoRA + early stop is the production recipe.
- Character-level entity generation from sentence embeddings fails (0.006): exact surface recovery needs decoder-scale capacity; selection over candidates replaces generation.
- LLM-oracle distillation with per-sentence labels fails (0.263): dense but inconsistent labels are unlearnable — label consistency dominates label density.

## [0.4.4] - 2026-08-26

Consolidates 0.3.0 → 0.4.4: the structured-knowledge (concept → graph) paradigm, its fidelity benchmarks, and the literal-recovery data-level fixes.

### Added
- **Structured-knowledge paradigm (concept → graph):** non-autoregressive `GraphDecoder` (concept → nodes + labeled adjacency, presets 1.4M/5.8M/29M), `graph_metrics` (triple F1, GED-proxy, tool-call F1), paradigm FLOP accounting in `compute`, and **exp011**: RTX 5070 benchmark → GraphDecoder **1074× faster** wall-clock (0.013 vs 13.96 ms/concept) and 144× in FLOPs than the SONAR text decoder. Product decision: a structured-knowledge model, not a prose model.
- **exp012** (graph fidelity): trained GraphDecoder recovers tool-call graphs from SONAR embeddings at **Triple F1 = 1.000** held-out, including never-seen combinations — the same content where the 605M text decoder produced 0.3% valid JSON.
- **exp013/exp014** (numeric ceiling + token baseline): single-label targets fail on unseen exact integers (0.000); the char-level token baseline reads them verbatim (0.983). Verdict framed per field: graphs win logical structure at 36× fewer FLOPs / 315× less wall-clock; tokens win the exact literal.
- **exp016** (digits-as-nodes + digit spacing): decomposing integers into digit nodes recovers unseen exact integers at 0.956; spacing the digits in the source text ("400" → "4 0 0") raises it to **0.983**. Includes the honest correction: the exp013 "SONAR does not encode the value" conclusion was an artifact of the linear probe and single-label target.
- **exp017** (chars-as-nodes): the same trick mapped to open-vocab strings — 0.899 exact on unseen short strings (L=4, spaced); cost advantage holds at **2881×** even at L=32. Long arbitrary strings (L≥12) remain copy-channel territory.
- Production preprocessing (`preprocess`): language-aware code sanitization (pygments), secret anonymization (curated regexes), prose corruption filtering (unicodedata), and gated digit spacing.
- Multilingual concept factory (`multilingual_factory`): 14 open sources normalized to a canonical `DocRecord`, frozen 75/15/10 prose/code/tool-call mix, modality-aware segmentation, resumable at-scale encoding.
- `train_loop_ce`: training with the propagated-CE objective in the production `train_loop`, memory-safe minibatching and **resumable checkpoints** (enables long CE runs / spot GPUs). Test with a simulated celoss on CPU.
- **exp002b** (composite-label gate): closes the exp002 limitation. With "bad = chrF<60 OR structural JSON break", the JSON failure rate goes from 0.8% to 99.8%, and the surface gate improves to AUC 0.969 / 91% precision @ 90% recall. Reinforces adaptive-resolution viability for the agentic case.
- **exp007** (pilot scaling): tiny (0.66M) and 39M give the same held-out CE (~7.88) → at small data scale the bottleneck is data, not capacity. The next experiment must scale data, not the model.
- **exp008** (data scaling, 4 points + 3 seeds): scaling 160→800→2500→5000 docs drops model CE 7.89→7.58→7.29→6.72 and the gap vs the marginal prior changes sign and GROWS (+0.133→+0.052→−0.265→−0.934). The advantage not only appears but grows with data. The 2500-doc crossover is robust across 3 seeds (gaps −0.265/−0.294/−0.108).

### Fixed
- **Metric bug in the generalization evaluation** (`eval_ce`): CE was weighted by number of concepts instead of tokens, making it batch-dependent. Fixed with `SonarCELoss.loss_sum` (batch-invariant bits/token, test `test_loss_sum_matches_mean`). **This corrects the exp006 verdict**: the model beats persistence but NOT the mean at pilot scale (it was previously, and wrongly, claimed to beat both).

## [0.2.3] - 2026-08-26

Token-baseline infrastructure + matched-compute methodology (for review before execution).

### Added
- `cogito_estella.model.token_baseline.TokenTransformer`: decoder-only token baseline reusing the ConceptTransformer blocks (same recipe: RoPE, RMSNorm, SwiGLU) → the comparison is about the "currency" (concept vs token), not the architecture. Tests: forward, causality, overfit.
- Rigorous protocol for the matched-compute comparison (the experiment that defines the efficiency thesis), with confounds, compute definition and victory criteria, subject to review before execution.

### Notes
- Confirmed: with the NLLB vocab (256206), the token baseline is dominated by embedding+head (262M of 300M at dim 512) → the comparison must be matched-FLOPs, not matched-params.

## [0.2.2] - 2026-08-26

Generalization pilot + memory robustness.

### Added
- **exp006** (generalization pilot): the CE-trained model generalizes to unseen documents — held-out CE 7.90 vs persistence 9.76 vs mean 9.18. Small-scale pilot (0.66M, 160 docs); the matched-compute token baseline is the next milestone.
- `SonarCELoss.max_tokens` (default 96): truncates long units to bound logits memory (256k vocab) — one pathological unit inflated the padding of the whole minibatch.

## [0.2.1] - 2026-08-26

The REAL training objective: cross-entropy propagated through the frozen SONAR decoder (SONAR-LLM mechanism).

### Added
- `cogito_estella.model.sonar_loss.SonarCELoss`: computes CE with teacher forcing through the frozen SONAR decoder; the gradient flows to the predicted embedding, not the decoder. Loads in bf16 for memory.
- `cogito_estella.model.train.next_concept_ce`: next-concept CE objective (flattens [B,T] concepts, groups by language for the correct lang tag).
- **exp005** (overfit with real CE): tiny reduces CE 16.67→4.62 (−72%) on the RTX 5070 → the scientific objective works end-to-end. Sanity check: true embedding CE~0.3, random CE~20.

### Notes
- The production `train_loop` remains on MSE; CE integration (with a text-carrying dataset) and EOS handling are v0.2.2.

## [0.2.0] - 2026-08-26

Concept-model backbone + training loop, validated end-to-end.

### Added
- `cogito_estella.model.transformer.ConceptTransformer`: Llama-3-style decoder-only (RoPE, RMSNorm, SwiGLU, causal attention) operating in the 1024-dim SONAR space; tiny/39M/100M/300M presets.
- `cogito_estella.model.train`: training loop (MSE next-concept), AdamW + cosine LR + grad clip + bf16, resumable checkpoints; `build_sequences` groups concepts by doc without crossing boundaries.
- **exp003** (overfit smoke test): tiny (6221×) and 39M (6162×) overfit real SONAR embeddings on the RTX 5070 → full pipeline validated.

### Notes
- v0.2.0 validates engineering (forward/backward/pipeline), not science. The real objective (CE propagated through the frozen SONAR decoder, SONAR-LLM style) is v0.2.1.

## [0.1.0] - 2026-08-26

Concept factory (SaT segmentation + store) and adaptive-resolution validation.

### Added
- `cogito_estella.segmenter.Segmenter`: SaT wrapper (sat-3l-sm, half precision on GPU) robust to style/corruption.
- `cogito_estella.concept_store`: memory-mapped shards (fp16 embedding + raw text + metadata) with `ShardWriter`/`ConceptDataset`.
- `cogito_estella.gate_features`: 9 cheap surface features for the gate.
- **exp001** (segmentation ablation): SaT rescues code (chrF 39.9→89.0, collapse 12.4%→0%); length/boundary confound documented.
- **exp002** (gate feasibility): round-trip failure is predictable at AUC 0.93 from surface features (they beat the SONAR embedding) → empirical basis for adaptive resolution.

### Fixed
- `SonarCodec` resilient to CUDA OOM (adaptive batch splitting) when decoding long code units on a 12 GB GPU.

### Changed
- `SonarCodec` exposes `encode`/`decode` separately (roundtrip composes them).

## [0.0.1] - 2026-08-25

### Added
- Repository scaffold: structure, versioning standards (SemVer, Keep a Changelog, Conventional Commits).
- `cogito_estella.metrics`: chrF, exact match, numeric fidelity, JSON validity/equivalence.
- `cogito_estella.sampling`: category-based sampling (deterministic synthetics, HuggingFace streaming, local code fallback).
- `cogito_estella.sonar_codec.SonarCodec`: round-trip wrapper over SONAR (fairseq2).
- **Experiment zero**: SONAR round-trip fidelity measured across 5 categories, N=300.

### Fixed
- Round-trip sample grouping must be by (category, language), not category alone — otherwise SONAR translates instead of reconstructing.

### Findings
- English and Spanish prose: SONAR reconstructs with high fidelity (median chrF 93.0 / 80.4) — frozen-encoder path validated for v0.1–v0.3, with a watch on the es-vs-en gap.
- JSON/tool-calls: high textual fidelity (chrF 86.3) but near-zero structural validity (json_equiv 0.3%) — confirms concept↔token adaptive resolution is necessary, not optional, for structured output.
- Code: severe degradation (median chrF 49.5) with a catastrophic collapse mode on out-of-distribution content (shell/security commands, Windows APIs).
