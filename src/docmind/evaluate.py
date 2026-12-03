"""Retrieval + answer evaluation against a labelled question set.

    python -m docmind.evaluate --docs data/sample_docs --qa data/eval_qa.json
"""
from __future__ import annotations

import argparse
import json

from .generate import ExtractiveAnswerer
from .pipeline import DocMind


def evaluate(dm: DocMind, qa: list[dict], k: int = 3) -> dict:
    answerer = ExtractiveAnswerer()
    results = {}
    for method in ("bm25", "dense", "hybrid"):
        hit1 = hitk = rr = 0.0
        for item in qa:
            hits = dm.search(item["question"], k=10, method=method)
            ranks = [i for i, h in enumerate(hits, 1) if h["source"] == item["source"]
                     and item["evidence"].lower() in h["text"].lower()]
            if ranks:
                r = ranks[0]
                hit1 += r == 1
                hitk += r <= k
                rr += 1 / r
        n = len(qa)
        results[method] = {"hit@1": round(hit1 / n, 3), f"hit@{k}": round(hitk / n, 3), "mrr": round(rr / n, 3)}

    answered = correct = 0
    for item in qa:
        ans = answerer.answer(item["question"], dm.search(item["question"], k=3))
        answered += ans.confident
        correct += ans.confident and item["evidence"].lower() in ans.text.lower()
    results["extractive_answer_contains_evidence"] = round(correct / len(qa), 3)
    return results


def abstention_rate(dm: DocMind, questions: list[str]) -> float:
    answerer = ExtractiveAnswerer()
    return sum(not answerer.answer(q, dm.search(q, k=3)).confident for q in questions) / len(questions)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/sample_docs")
    ap.add_argument("--qa", default="data/eval_qa.json")
    ap.add_argument("--max-words", type=int, default=70)
    ap.add_argument("--overlap", type=int, default=20)
    a = ap.parse_args()
    data = json.load(open(a.qa))
    dm = DocMind(max_words=a.max_words, overlap_words=a.overlap).index(a.docs)
    print(f"{len(dm.chunks)} chunks indexed from {a.docs}\n")
    res = evaluate(dm, data["answerable"])
    print(f"{'method':8s} {'hit@1':>6s} {'hit@3':>6s} {'MRR':>6s}")
    for m in ("bm25", "dense", "hybrid"):
        r = res[m]
        print(f"{m:8s} {r['hit@1']:6.3f} {r['hit@3']:6.3f} {r['mrr']:6.3f}")
    print(f"\nextractive answers containing the gold evidence: {res['extractive_answer_contains_evidence']:.1%}")
    print(f"abstention on out-of-scope questions: {abstention_rate(dm, data['unanswerable']):.1%}")
