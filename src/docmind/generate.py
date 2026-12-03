"""Answer generation.

`ExtractiveAnswerer` works fully offline: it selects the most query-relevant sentences from the
retrieved chunks. `LLMAnswerer` sends the same chunks to Claude with a grounding prompt and asks
for inline [n] citations. Both abstain when the evidence is weak.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .text import sentences, tokenize


@dataclass
class Answer:
    text: str
    sources: list[dict]
    confident: bool
    mode: str


def coverage(query: str, passage: str) -> float:
    """Fraction of the query's content words found in the passage (a cheap groundedness signal)."""
    q = set(tokenize(query))
    return len(q & set(tokenize(passage))) / len(q) if q else 0.0


ABSTAIN = "I couldn't find a reliable answer to that in the indexed documents."


class ExtractiveAnswerer:
    mode = "extractive"

    def __init__(self, max_sentences: int = 2, min_coverage: float = 0.34):
        self.max_sentences, self.min_coverage = max_sentences, min_coverage

    def answer(self, query: str, hits: list[dict]) -> Answer:
        sources = [{"n": i + 1, "source": h["source"], "chunk_id": h["chunk_id"], "score": round(h["score"], 4)}
                   for i, h in enumerate(hits)]
        if not hits or coverage(query, hits[0]["text"]) < self.min_coverage:
            return Answer(ABSTAIN, sources, False, self.mode)
        q_terms = set(tokenize(query))
        scored = []
        for rank, hit in enumerate(hits):
            for sent in sentences(hit["text"]):
                terms = set(tokenize(sent))
                overlap = len(q_terms & terms) / (len(q_terms) or 1)
                scored.append((overlap - 0.02 * rank, rank, sent))
        scored.sort(key=lambda t: -t[0])
        picked, seen = [], set()
        for _, rank, sent in scored:
            if sent not in seen and len(picked) < self.max_sentences:
                picked.append((rank, sent))
                seen.add(sent)
        text = " ".join(f"{s} [{r + 1}]" for r, s in sorted(picked))
        return Answer(text, sources, True, self.mode)


class LLMAnswerer:
    """Requires `pip install anthropic` and ANTHROPIC_API_KEY. Model is configurable via DOCMIND_MODEL."""

    mode = "llm"
    SYSTEM = ("You answer questions using ONLY the numbered context passages. Cite passages inline like [1] or [2]. "
              "If the context does not contain the answer, reply exactly: " + ABSTAIN)

    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("DOCMIND_MODEL", "claude-sonnet-5-5")

    def answer(self, query: str, hits: list[dict]) -> Answer:
        sources = [{"n": i + 1, "source": h["source"], "chunk_id": h["chunk_id"], "score": round(h["score"], 4)}
                   for i, h in enumerate(hits)]
        context = "\n\n".join(f"[{i + 1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
        msg = self.client.messages.create(
            model=self.model, max_tokens=500, system=self.SYSTEM,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        return Answer(text, sources, ABSTAIN not in text, self.mode)


def make_answerer(mode: str = "auto"):
    if mode == "extractive":
        return ExtractiveAnswerer()
    if mode == "llm" or (mode == "auto" and os.getenv("ANTHROPIC_API_KEY")):
        try:
            return LLMAnswerer()
        except ImportError:
            if mode == "llm":
                raise
    return ExtractiveAnswerer()
