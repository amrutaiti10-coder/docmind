"""Command line interface.

    docmind index data/sample_docs
    docmind ask "Why does Adam use bias correction?"
    docmind chat
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import DocMind

DEFAULT_INDEX = "docmind.index"


def _print_answer(ans) -> None:
    print(f"\n{ans.text}\n")
    if ans.confident:
        for s in ans.sources:
            print(f"  [{s['n']}] {s['source']}  (chunk {s['chunk_id']}, score {s['score']})")
        print()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="docmind", description="Ask questions about your documents")
    ap.add_argument("--index-file", default=DEFAULT_INDEX)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="build an index from a folder of .txt/.md/.pdf files")
    p.add_argument("folder")
    p.add_argument("--max-words", type=int, default=120)
    p.add_argument("--overlap", type=int, default=30)
    p.add_argument("--dense", choices=["lsa", "sbert"], default="lsa")

    for name in ("ask", "chat"):
        q = sub.add_parser(name)
        q.add_argument("--k", type=int, default=4)
        q.add_argument("--method", choices=["hybrid", "bm25", "dense"], default="hybrid")
        q.add_argument("--mode", choices=["auto", "extractive", "llm"], default="auto")
        if name == "ask":
            q.add_argument("question")

    a = ap.parse_args(argv)
    if a.cmd == "index":
        dm = DocMind(a.dense, a.max_words, a.overlap).index(a.folder)
        dm.save(a.index_file)
        print(f"indexed {len(dm.chunks)} chunks from {a.folder} -> {a.index_file}")
        return

    if not Path(a.index_file).exists():
        raise SystemExit(f"no index at {a.index_file}; run `docmind index <folder>` first")
    dm = DocMind.load(a.index_file)
    if a.cmd == "ask":
        _print_answer(dm.ask(a.question, a.k, a.method, a.mode))
    else:
        print("DocMind chat. Empty line to quit.")
        while (q := input("\n> ").strip()):
            _print_answer(dm.ask(q, a.k, a.method, a.mode))


if __name__ == "__main__":
    main()
