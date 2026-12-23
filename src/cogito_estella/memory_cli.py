"""The memory from a command line: `cogito-estella remember|recall|forget`, for a harness in
any language, and `cogito-estella hook`, for agents that run a command on every turn."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from cogito_estella.memory import RECALL_BUDGET, RELEVANT, Memory

HOOK_BUDGET = 300               # tokens added to a prompt nobody asked memory for
HOOK_WAIT = 20                  # seconds an agent gives the hook

# event names per agent: (a prompt is about to be sent, the turn ended, the context is about
# to be compacted). Claude Code and Codex share theirs; Gemini CLI has its own
PROMPT = ("UserPromptSubmit", "BeforeAgent")
ENDED = ("Stop", "AfterAgent")
COMPACTS = ("PreCompact", "PreCompress")
HOOK_FILES = {"claude-code": (".claude/settings.json", ("UserPromptSubmit", "Stop", "PreCompact"), 1),
              "codex": ("~/.codex/hooks.json", ("UserPromptSubmit", "Stop", "PreCompact"), 1),
              "gemini": (".gemini/settings.json", ("BeforeAgent", "AfterAgent", "PreCompress"),
                         1000)}            # its timeouts are in milliseconds

_SECRETS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\b(?:sk|pk|rk)[-_](?=[\w\-]*\d)[\w\-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_\w{20,}"
    r"|\bglpat-[\w\-]{16,}|\bxox[abprs]-[\w\-]{10,}|\bA[KS]IA[A-Z0-9]{16}\b|\bAIza[\w\-]{30,}"
    r"|\bhf_[A-Za-z0-9]{20,}|\bnpm_[A-Za-z0-9]{20,}|\bpypi-[\w\-]{20,}"
    r"|\beyJ[\w\-]{10,}\.[\w\-]{10,}\.[\w\-]{5,}", re.DOTALL)
_ASSIGNED = re.compile(r"(?i)\b(\w*(?:passw(?:or)?d|contraseña)\w*[\"']?\s*[:=]\s*[\"']?)[^\s\"',;]{4,}"
                       r"|\b(\w*(?:secret|api[_-]?key|token)\w*[\"']?\s*[:=]\s*[\"']?)"
                       r"(?=[^\s\"',;]*\d)[^\s\"',;]{12,}")


def redact(text: str) -> str:
    """`text` without what looks like a credential: a hook stores every prompt unseen."""
    return _ASSIGNED.sub(lambda m: (m[1] or m[2]) + "[secret]", _SECRETS.sub("[secret]", text))


def project_folder(cwd: str | None) -> Path:
    """The project a hook runs for: the agent's own variable, else the nearest folder over
    `cwd` that has a `.cogito` or is a repository, else `cwd`."""
    for name in ("CLAUDE_PROJECT_DIR", "GEMINI_PROJECT_DIR"):
        if os.environ.get(name):
            return Path(os.environ[name])
    here = Path(cwd or ".").resolve()
    for mark in (".cogito", ".git"):
        for d in (here, *here.parents):
            if (d / mark).exists():
                return d
    return here


def on_event(event: dict, memory: Memory, budget: int = HOOK_BUDGET) -> dict | None:
    """What one hook event does to `memory`, and the JSON the agent reads, if any."""
    name, session = event.get("hook_event_name", ""), str(event.get("session_id") or "")
    if name in PROMPT:
        prompt = event.get("prompt") or ""
        if not isinstance(prompt, str) or not prompt.strip() or prompt.lstrip().startswith("/"):
            return None                            # a command to the agent, not a message
        past = memory.recall(prompt, budget=budget, relevant=RELEVANT,
                             exclude=memory.in_context(session))
        memory.remember(redact(prompt), session=session, speaker="user")
        if not past:
            return None
        from cogito_estella.mcp.server import MEMORY_TEMPLATE
        return {"hookSpecificOutput": {"hookEventName": name,
                                       "additionalContext": MEMORY_TEMPLATE.format(past=past)}}
    if name in ENDED:
        reply = event.get("last_assistant_message") or event.get("prompt_response")
        if isinstance(reply, str) and reply.strip():
            memory.remember(redact(reply), session=session, speaker="assistant")
    elif name in COMPACTS:
        memory.compacted(session)
    return None


def hook_config(agent: str, command: str) -> tuple[str, dict]:
    """(the file, the entries to add to it) that make `agent` call the hook."""
    path, events, second = HOOK_FILES[agent]
    entry = {"type": "command", "command": command, "timeout": HOOK_WAIT * second}
    return path, {"hooks": {e: [{"hooks": [entry]}] for e in events}}


def _hook(ns) -> int:
    if ns.print_for:
        exe = Path(sys.executable).parent / ("cogito-estella.exe" if os.name == "nt"
                                             else "cogito-estella")
        path, config = hook_config(ns.print_for,
                                   f'"{exe}" hook' if exe.exists() else "cogito-estella hook")
        print(f"Add to {path}:", file=sys.stderr)
        print(json.dumps(config, indent=2))
        return 0
    try:                                           # a memory that fails must not stop the agent
        event = json.loads(sys.stdin.read())
        memory = Memory(ns.dir or project_folder(event.get("cwd")) / ".cogito")
        out = on_event(event, memory, ns.budget or HOOK_BUDGET)
        memory.close()
        if out:
            print(json.dumps(out))
    except Exception as exc:                       # noqa: BLE001
        print(f"cogito-estella hook: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


def _lines(stream) -> list[dict]:
    items = []
    for n, line in enumerate(stream, 1):
        if line.strip():
            try:
                item = json.loads(line)
                item["text"]
            except (ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"cogito-estella: line {n} is not a JSON object with "
                                 '"text"') from exc
            items.append(item)
    return items


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="cogito-estella", description=__doc__)
    sub = ap.add_subparsers(dest="kind", required=True)
    for kind, text in (("remember", "keep a message"), ("recall", "find past messages"),
                       ("forget", "delete messages"), ("hook", "serve one hook event")):
        p = sub.add_parser(kind, help=text)
        p.add_argument("--dir", type=Path, default=None if kind == "hook" else Path(".cogito"),
                       help="where the memory is kept (default: ./.cogito)")
        if kind == "remember":
            p.add_argument("text", help='the message, or "-" for JSON lines on stdin: '
                                        '{"text", "session", "speaker", "id", "at"}')
            p.add_argument("--speaker", default="")
        if kind == "recall":
            p.add_argument("question")
            p.add_argument("--exclude", action="append", default=[], metavar="ID")
        if kind in ("remember", "forget"):
            p.add_argument("--id")
        if kind != "hook":
            p.add_argument("--session", default="" if kind == "remember" else None)
        if kind in ("recall", "hook"):
            p.add_argument("--budget", type=int, default=None,
                           help=f"tokens (default {RECALL_BUDGET if kind == 'recall' else HOOK_BUDGET})")
        if kind == "hook":
            p.add_argument("--print", dest="print_for", choices=sorted(HOOK_FILES),
                           help="only print the configuration that makes this agent call it")
    ns = ap.parse_args(argv)
    if ns.kind == "hook":
        return _hook(ns)
    if ns.kind == "forget" and (ns.id is None) == (ns.session is None):
        ap.error("forget needs --id or --session")
    memory = Memory(ns.dir)
    if ns.kind == "remember":
        ids = memory.remember_all(_lines(sys.stdin)) if ns.text == "-" else \
            memory.remember_all([{"text": ns.text, "session": ns.session,
                                  "speaker": ns.speaker, "id": ns.id}])
        print("\n".join(ids))
        return 0
    if ns.kind == "recall":
        text = memory.recall(ns.question, budget=ns.budget, session=ns.session,
                             exclude=ns.exclude)
        print(text or "Nothing in memory matches this.")
        return 0 if text else 1
    print(memory.forget(ns.id, session=ns.session))
    return 0
