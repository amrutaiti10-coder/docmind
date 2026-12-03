from __future__ import annotations

from dataclasses import dataclass

from .loaders import Document
from .text import sentences


@dataclass
class Chunk:
    id: int
    source: str
    text: str


def chunk_document(doc: Document, max_words: int = 120, overlap_words: int = 30) -> list[str]:
    """Sentence-aware sliding window: chunks never cut a sentence in half, and consecutive chunks
    share ~`overlap_words` words so facts spanning a boundary stay retrievable."""
    sents = sentences(doc.text)
    chunks: list[list[str]] = []
    current: list[str] = []
    count = 0
    for sent in sents:
        n = len(sent.split())
        if current and count + n > max_words:
            chunks.append(current)
            tail: list[str] = []
            kept = 0
            for prev in reversed(current):  # carry over trailing sentences as overlap
                kept += len(prev.split())
                if kept > overlap_words:
                    break
                tail.insert(0, prev)
            current, count = tail, sum(len(s.split()) for s in tail)
        current.append(sent)
        count += n
    if current:
        chunks.append(current)
    return [" ".join(c) for c in chunks]


def chunk_corpus(docs: list[Document], max_words: int = 120, overlap_words: int = 30) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        for text in chunk_document(doc, max_words, overlap_words):
            out.append(Chunk(len(out), doc.source, text))
    return out
