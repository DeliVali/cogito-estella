"""What was said survives the session, is found by a question, and can be forgotten."""
import io
import json
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timedelta

import pytest

from cogito_estella import Estella, Memory
from cogito_estella.mcp.server import NOTHING, Tools, build_server, parse_args, register_rest
from cogito_estella.mcp.store import GraphStore, TextOnlyExtractor
from cogito_estella.mcp.tokens import ntok
from cogito_estella.memory import HEAD, PIECE, pieces
from cogito_estella.memory_cli import hook_config, on_event, redact, run

DAY = datetime(2026, 3, 4, 12).astimezone()
TALK = [("s1", "user", "Which port does the staging database use?"),
        ("s1", "assistant", "It listens on 5433, because 5432 was taken."),
        ("s1", "user", "Good. Deploys happen on Tuesdays."),
        ("s2", "user", "I prefer tabs over spaces in Go files."),
        ("s2", "assistant", "Noted, gofmt does that anyway.")]


@pytest.fixture
def memory(tmp_path):
    m = Memory(tmp_path)
    m.remember_all({"session": s, "speaker": w, "text": t, "id": f"{s}-{i}",
                    "at": DAY + timedelta(days=int(s[1]), minutes=i)}
                   for i, (s, w, t) in enumerate(TALK))
    return m


def test_an_answer_is_found_by_the_question_before_it(memory):
    text = memory.recall("what is the port of the staging database?")
    assert text.startswith(HEAD) and "[2026-03-05]" in text
    assert text.index("user: Which port") < text.index("assistant: It listens on 5433")


def test_memory_outlives_the_process(memory, tmp_path):
    memory.close()
    again = Memory(tmp_path)
    assert len(again) == 5 and "Tuesdays" in again.recall("when do we deploy?")


def test_nothing_matches_nothing(memory, tmp_path):
    assert memory.recall("quantum chromodynamics") == ""
    assert Memory(tmp_path / "empty").recall("anything") == ""
    assert memory.recall("the of and") == ""


def test_other_forms_and_accents_of_a_word_meet(tmp_path):
    m = Memory(tmp_path)
    m.remember("Melanie painted a sunrise.")
    m.remember("La contraseña del panel cambió ayer; ahora la guarda Ana.")
    assert "sunrise" in m.recall("what has she been painting?")
    assert "Ana" in m.recall("quien guarda la contrasena?")
    assert m.recall("¿qué es lo que hay para mí?") == ""       # only function words


def test_filters(memory):
    q = "port deploy tabs"
    assert "5433" not in memory.recall(q, session="s2") and "tabs" in memory.recall(q, session="s2")
    assert {h.session for h in memory.search(q, session=["s1"])} == {"s1"}
    assert "s1-0" not in {h.id for h in memory.search(q, exclude=["s1-0"])}
    assert {h.session for h in memory.search(q, since=DAY + timedelta(days=2))} == {"s2"}
    assert {h.session for h in memory.search(q, until="2026-03-05T23:59:59")} == {"s1"}


def test_a_date_in_the_question_finds_its_day(memory):
    assert memory.search("what happened on 2026-03-06?")[0].session == "s2"


def test_forgotten_text_leaves_the_answers_and_the_disk(memory, tmp_path):
    assert memory.forget("s1-1") == 1 and memory.forget("s1-1") == 0
    assert "5433" not in memory.recall("which port does the staging database use?")
    assert memory.forget(session="s2") == 2 and len(memory) == 2
    assert not memory.recall("tabs spaces gofmt")
    memory.close()
    assert not any(b"5433" in f.read_bytes() for f in tmp_path.iterdir())
    with pytest.raises(ValueError):
        Memory(tmp_path).forget()


def test_an_id_seen_before_replaces_its_message(memory):
    memory.remember("The staging database moved to port 6000.", id="s1-1", session="s1")
    text = memory.recall("which port does the staging database use?")
    assert "6000" in text and "5433" not in text and len(memory) == 5


def test_two_processes_share_one_memory(memory, tmp_path):
    other = Memory(tmp_path)                       # its own connection, as another process has
    other.remember("The mascot is an axolotl.")
    assert "axolotl" in memory.recall("what is the mascot?")
    memory.forget("s1-1")
    assert "5433" not in other.recall("which port does the staging database use?")


def test_threads_can_write_and_read_at_once(tmp_path):
    m, failed = Memory(tmp_path), []

    def work(k):
        try:
            for i in range(25):
                m.remember(f"fact {k}-{i} about the parser", session=str(k))
                assert m.recall("what about the parser?")
        except Exception as exc:                   # noqa: BLE001
            failed.append(exc)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not failed and len(m) == 100


def test_the_followed_index_answers_as_a_fresh_one(memory, tmp_path):
    memory.forget("s1-2")
    memory.remember("The cache lives in Redis.", session="s1", speaker="user", at=DAY)
    fresh = Memory(tmp_path)
    for q in ("where does the cache live?", "which port?", "tabs or spaces?"):
        a, b = memory.search(q), fresh.search(q)
        assert [h.id for h in a] == [h.id for h in b]


def test_a_long_message_is_paid_for_by_its_part(tmp_path):
    m = Memory(tmp_path)
    filler = "\n".join(f"Step {i} compiled another module without a warning." for i in range(200))
    m.remember(filler + "\nThe build failed because libfoo was missing.\n" + filler)
    text = m.recall("why did the build fail? libfoo", budget=120)
    assert "libfoo was missing" in text and "…" in text and ntok(text) <= 120


@pytest.mark.parametrize("text", ["short", "a b " * 900, "x" * 2000,
                                  "One. Two! Three? " * 60, "línea\n\n" * 200, "一二三。" * 300])
def test_pieces_cover_the_text(text):
    spans = pieces(text)
    assert all(0 < b - a <= 2 * PIECE for a, b in spans)
    kept = "".join(text[a:b] for a, b in spans)
    assert "".join(kept.split()) == "".join(text.split())


@pytest.mark.parametrize("budget", [60, 100, 300])
def test_a_reply_keeps_to_its_budget(tmp_path, budget):
    m = Memory(tmp_path)
    m.remember_all({"text": f"The parser test number {i} failed on line {i * 7}.",
                    "session": str(i % 9), "at": DAY + timedelta(days=i)} for i in range(90))
    text = m.recall("which parser test failed?", budget=budget)
    assert text and ntok(text) <= budget


def test_a_memory_folder_stays_out_of_commits(tmp_path):
    m = Memory(tmp_path / ".cogito")
    assert (tmp_path / ".cogito/.gitignore").read_text() == "*\n"
    assert m.path.stat().st_mode & 0o077 == 0 or __import__("os").name == "nt"


# -- in front of a question --------------------------------------------------------------

def test_context_joins_documents_and_memory(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/a.md").write_text("The API listens on port 8080. " * 3 + "It is new. " * 200)
    e = Estella(tmp_path / "docs", vectors=False, memory=tmp_path / "m")
    e.remember("We moved the API port to 9090 for the demo.", speaker="user")
    text = e.context("Which port does the API use?")
    assert text.index("9090") < text.index("8080") < text.index("Question: Which port")
    assert "9090" not in e.context("Who painted the ceiling of the chapel?")
    assert e.recall("API port") and e.forget(session="") == 1
    alone = Estella(vectors=False, memory=Memory(":memory:"))
    assert alone.context("Hello there?") == "Hello there?"
    with pytest.raises(RuntimeError):
        Estella(vectors=False).remember("x")


# -- MCP and HTTP ------------------------------------------------------------------------

def _tools(memory, **kw):
    return Tools(GraphStore(extractor=TextOnlyExtractor()), "compact", memory=memory, **kw)


def _names(server):
    return {t.name for t in server._tool_manager.list_tools()}


def test_the_mcp_tools(memory):
    t = _tools(memory)
    assert {"ask", "recall", "remember", "forget"} <= _names(build_server(t.store, t))
    alone = _tools(memory, documents=False)
    assert _names(build_server(alone.store, alone)) == {"recall", "remember", "forget"}
    assert _names(build_server(t.store, Tools(t.store, "compact"))) == {"ask", "ingest"}
    assert t.recall("when do we deploy?").count("Tuesdays") == 1
    assert t.recall("chromodynamics") == NOTHING
    assert t.remember("The mascot is an axolotl.") == "remembered" and "axolotl" in t.recall("mascot?")
    assert "memories contain" in t.forget("a") and len(memory) == 6    # not one: none
    assert t.forget("The mascot is an axolotl.") == "forgotten" and len(memory) == 5
    assert "nothing" in t.forget("  ") and "nothing" in t.remember(" ")


def test_the_memory_flags():
    ns = parse_args(["--memory"])
    assert ns.memory_only and ns.lite and ns.profile == "compact"
    ns = parse_args(["docs/", "--memory-dir", "x"])
    assert ns.memory and not ns.memory_only
    assert not parse_args(["docs/"]).memory and parse_args([]).profile == "full"


def test_the_http_routes(memory):
    from starlette.testclient import TestClient
    t = _tools(memory, documents=False)
    server = build_server(t.store, t)
    register_rest(server, t)
    http = TestClient(server.streamable_http_app())
    got = http.post("/remember", json={"messages": [
        {"text": "The mascot is an axolotl.", "session": "s9", "id": "a"}]})
    assert got.json() == {"ids": ["a"]}
    assert "axolotl" in http.post("/recall", json={"question": "mascot?"}).text
    assert http.post("/recall", json={"question": "mascot?", "exclude": ["a"]}).text == NOTHING
    assert "axolotl" in http.post("/context", json={"question": "Who is the mascot axolotl?"}).text
    assert http.post("/forget", json={"session": "s9"}).json() == {"forgotten": 1}
    assert http.post("/forget", json={}).status_code == 400
    assert http.post("/remember", json={"txt": "x"}).status_code == 400
    # what a page in the browser could send
    assert http.post("/remember", json={"text": "x"},
                     headers={"origin": "https://evil.example"}).status_code == 403
    assert http.post("/remember", content='{"text": "x"}',
                     headers={"content-type": "text/plain"}).status_code == 415
    assert len(memory) == 5


# -- the command line and the hook -------------------------------------------------------

def test_the_commands(tmp_path, capsys, monkeypatch):
    d = ["--dir", str(tmp_path)]
    assert run(["remember", *d, "--session", "a", "Deploys happen on Tuesdays."]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO('{"text": "The mascot is an axolotl.", "id": "m"}\n'))
    assert run(["remember", *d, "-"]) == 0
    capsys.readouterr()
    assert run(["recall", *d, "when do we deploy?"]) == 0 and "Tuesdays" in capsys.readouterr().out
    assert run(["recall", *d, "chromodynamics"]) == 1
    assert run(["forget", *d, "--id", "m"]) == 0 and run(["recall", *d, "mascot"]) == 1
    monkeypatch.setattr("sys.stdin", io.StringIO("not json\n"))
    with pytest.raises(SystemExit):
        run(["remember", *d, "-"])


@pytest.mark.parametrize(("ask", "end", "field", "compact"), [
    ("UserPromptSubmit", "Stop", "last_assistant_message", "PreCompact"),       # Claude Code, Codex
    ("BeforeAgent", "AfterAgent", "prompt_response", "PreCompress")])           # Gemini CLI
def test_a_hook_remembers_every_turn_and_adds_the_past(ask, end, field, compact):
    m = Memory(":memory:")
    say = lambda s, text: on_event({"hook_event_name": ask, "session_id": s, "prompt": text}, m)
    assert say("one", "Which port does the staging database use?") is None
    assert on_event({"hook_event_name": end, "session_id": "one",
                     field: "It listens on 5433."}, m) is None
    question = "remind me, which port was the staging database on?"
    assert say("one", question) is None            # still in this session's context
    out = say("two", question)["hookSpecificOutput"]
    assert out["hookEventName"] == ask and "assistant: It listens on 5433." in out["additionalContext"]
    on_event({"hook_event_name": compact, "session_id": "one"}, m)
    assert "5433" in say("one", question)["hookSpecificOutput"]["additionalContext"]
    before = len(m)
    assert say("two", "/clear") is None and say("two", "") is None and len(m) == before
    assert say("two", "thanks!") is None


def test_a_hook_never_stops_the_agent(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert run(["hook", "--dir", str(tmp_path)]) == 0
    seen = capsys.readouterr()
    assert not seen.out and "JSONDecodeError" in seen.err


def test_the_hook_keeps_to_the_project(tmp_path, capsys, monkeypatch):
    for name in ("CLAUDE_PROJECT_DIR", "GEMINI_PROJECT_DIR"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".git").mkdir()
    (tmp_path / "src/deep").mkdir(parents=True)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "UserPromptSubmit", "session_id": "s", "prompt": "The port is 5433.",
         "cwd": str(tmp_path / "src/deep")})))
    assert run(["hook"]) == 0
    rows = sqlite3.connect(tmp_path / ".cogito/memory.db").execute("select text from memories")
    assert rows.fetchall() == [("The port is 5433.",)]


@pytest.mark.parametrize("agent", ["claude-code", "codex", "gemini"])
def test_the_printed_hook_is_what_the_agent_reads(agent, capsys):
    assert run(["hook", "--print", agent]) == 0
    printed = json.loads(capsys.readouterr().out)["hooks"]
    assert len(printed) == 3 and all(x[0]["hooks"][0]["command"].endswith("hook")
                                     for x in printed.values())
    assert hook_config(agent, "x")[1]["hooks"].keys() == printed.keys()


@pytest.mark.parametrize(("text", "gone"), [
    ("use sk-" + "a1b2c3" * 5 + " now", "a1b2c3"),
    ("ghp_abcdefghijklmnopqrstuvwxyz0123456789", "ghp_"),
    ('password = "hunter2x"', "hunter2x"), ("API_KEY=9f8e7d6c5b4a3f2e", "9f8e7d"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----", "MIIabc")])
def test_a_hook_does_not_store_credentials(text, gone):
    assert gone not in redact(text) and "[secret]" in redact(text)


@pytest.mark.parametrize("text", ["max_tokens = 1000000", "the token: budget is small",
                                  "how do I reset my password?", "task-force on-call"])
def test_ordinary_text_is_stored_as_it_is(text):
    assert redact(text) == text


@pytest.mark.parametrize("line", ["from cogito_estella import Memory", "import cogito_estella.memory",
                                  "from cogito_estella import Estella",
                                  "from cogito_estella.mcp import GraphStore, main"])
def test_each_entry_imports_alone(line):
    subprocess.run([sys.executable, "-c", line], check=True, timeout=60)
