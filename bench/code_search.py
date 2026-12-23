"""How often a reply names the file that answers, on questions Estella was not built from.

The 1,251 questions and their files are Semble's public annotations (63 repositories, 19
languages, https://github.com/MinishLab/semble/tree/main/benchmarks). Nothing here calls a model.

    git clone --depth 1 https://github.com/MinishLab/semble /tmp/semble
    python bench/code_search.py /tmp/semble/benchmarks /tmp/repos            # clones, then measures
    python bench/code_search.py /tmp/semble/benchmarks /tmp/repos --only httpx,gin

Recall: the share of the annotated files (`relevant` and `secondary`) named in a reply of at
most N tokens, averaged over the questions. The whole reply counts, headers and line numbers
included. `--half design|held-out` splits the repositories by alphabetical order: the
definition ranking was written looking at the first half only."""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

BUDGETS = (300, 500, 1000, 2000)


def checkout(spec: dict, repos: Path) -> Path:
    d = repos / spec["name"]
    if not (d / ".git").exists():
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        git = ["git", "-C", str(d)]
        subprocess.run([*git, "remote", "add", "origin", spec["url"]], check=True)
        subprocess.run([*git, "fetch", "-q", "--depth", "1", "origin", spec["revision"]], check=True)
        subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    return d / (spec.get("benchmark_root") or "")


def named_files(reply: str) -> set[str]:
    return {x[1:].split("]", 1)[0].split(" § ")[0] for x in reply.split("\n")[1:] if x[:1] == "["}


def same(a: str, b: str) -> bool:
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def measure(job) -> tuple[str, list]:
    from cogito_estella.mcp.store import GraphStore, TextOnlyExtractor
    spec, bench, repos = job
    store = GraphStore(extractor=TextOnlyExtractor())
    store.ingest_path(checkout(spec, repos), save=False)
    rows = []
    for t in json.loads((bench / "annotations" / f"{spec['name']}.json").read_text()):
        want = [x if isinstance(x, str) else x["path"]
                for x in t["relevant"] + t.get("secondary", [])]
        got = {}
        for b in BUDGETS:
            files = named_files(store.ask_compact(t["query"], b, "learned"))
            got[b] = sum(any(same(f, w) for f in files) for w in want) / len(want)
        rows.append((t.get("category", "?"), got))
    return spec["name"], rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("benchmarks", type=Path)
    ap.add_argument("repos", type=Path)
    ap.add_argument("--only", default="")
    ap.add_argument("--half", choices=("design", "held-out"))
    ap.add_argument("--jobs", type=int, default=4)
    ns = ap.parse_args()
    specs = sorted(json.loads((ns.benchmarks / "repos.json").read_text()), key=lambda s: s["name"])
    if ns.half:
        specs = specs[0 if ns.half == "design" else 1::2]
    if ns.only:
        specs = [s for s in specs if s["name"] in ns.only.split(",")]
    by = defaultdict(list)
    with Pool(ns.jobs) as pool:
        for name, rows in pool.imap_unordered(measure, [(s, ns.benchmarks, ns.repos) for s in specs]):
            print(f"  {name}: {len(rows)}", flush=True)
            for category, got in rows:
                by[category].append(got)
                by["all"].append(got)
    print("questions " + " " * 14 + "".join(f"{b:>8}" for b in BUDGETS))
    for k, v in by.items():
        print(f"{k:<16}{len(v):>8}" + "".join(f"{sum(x[b] for x in v) / len(v):>8.3f}" for b in BUDGETS))


if __name__ == "__main__":
    main()
