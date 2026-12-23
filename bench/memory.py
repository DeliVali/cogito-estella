"""How often `recall` brings back the messages that answer a question about a past conversation.

LoCoMo (https://github.com/snap-research/locomo, CC BY-NC 4.0, not included here) has ten
conversations of 19 to 32 sessions and 369 to 689 messages each, and questions with the
messages that answer them. Nothing here calls a model.

    git clone --depth 1 https://github.com/snap-research/locomo /tmp/locomo
    python bench/memory.py /tmp/locomo/data/locomo10.json

Recall: the share of a question's evidence messages in a reply of at most N tokens, averaged
over the questions. The questions made to have no answer (category 5) are left out. The
ranking was fitted on conversations 1 to 5; 6 to 10 are the held-out half."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

from cogito_estella.mcp.rank import LexicalScorer, rank_positive, tokenize
from cogito_estella.mcp.rerank import bm25_scores
from cogito_estella.mcp.store import GraphStore, TextOnlyExtractor
from cogito_estella.mcp.tokens import ntok
from cogito_estella.memory import Memory

BUDGETS = (300, 500, 1000)


def messages(conversation: dict) -> list[dict]:
    out = []
    for n in range(1, 100):
        for t in conversation.get(f"session_{n}", ()):
            at = datetime.strptime(conversation[f"session_{n}_date_time"],
                                   "%I:%M %p on %d %B, %Y").astimezone()
            photo = f" [shares {t['blip_caption']}]" if t.get("blip_caption") else ""
            out.append({"id": t["dia_id"], "session": f"s{n}", "speaker": t["speaker"],
                        "at": at, "text": t["text"] + photo})
    return out


def with_memory(msgs):
    memory = Memory(":memory:")
    memory.remember_all(msgs)
    return lambda q, budget: {h.id for h in memory.search(q, budget=budget)}


def with_ask(msgs):
    """Each message as a document of the lite index: Estella before it had a memory."""
    store = GraphStore(extractor=TextOnlyExtractor())
    for m in msgs:
        store.ingest_text(f"{m['speaker']} ({m['at']:%d %B %Y}): {m['text']}", m["id"], save=False)
    return lambda q, budget: set(re.findall(
        r"(?m)^\[(D\d+:\d+)", store.ask_compact(q, budget, "learned")))


def with_bm25(msgs):
    words = [tokenize(f"{m['speaker']} {m['text']}") for m in msgs]
    lex, cost = LexicalScorer(), [ntok(f"{m['speaker']}: {m['text']}") + 1 for m in msgs]
    lex.add([set(w) for w in words])

    def find(q, budget):
        got, left = set(), budget
        for i in rank_positive(bm25_scores(words, lex.idf_of, tokenize(q))):
            if cost[i] > left:
                break
            left -= cost[i]
            got.add(msgs[i]["id"])
        return got
    return find


def measure(build, data) -> str:
    recall, times = {b: [] for b in BUDGETS}, []
    for sample in data:
        msgs = messages(sample["conversation"])
        known, find = {m["id"] for m in msgs}, build(msgs)
        for q in sample["qa"]:
            want = [e for e in re.findall(r"D\d+:\d+", " ".join(q["evidence"])) if e in known]
            if q["category"] == 5 or not want:
                continue
            for b in BUDGETS:
                t0 = time.perf_counter()
                got = find(q["question"], b)
                times.append(time.perf_counter() - t0)
                recall[b].append(sum(e in got for e in want) / len(want))
    return "  ".join(f"{100 * statistics.mean(recall[b]):5.1f} %" for b in BUDGETS) + \
        f"   {1000 * statistics.median(times):.1f} ms   {len(recall[BUDGETS[0]])} questions"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data", type=Path, help="locomo10.json")
    ap.add_argument("--half", choices=("fitted", "held-out"), default="held-out")
    ns = ap.parse_args()
    data = json.loads(ns.data.read_text(encoding="utf-8"))
    data = data[5:] if ns.half == "held-out" else data[:5]
    print(f"{ns.half}, tokens: {BUDGETS}")
    for name, build in (("BM25 over messages", with_bm25), ("ask, a document each", with_ask),
                        ("Memory.recall", with_memory)):
        print(f"{name:22s}{measure(build, data)}", flush=True)


if __name__ == "__main__":
    main()
