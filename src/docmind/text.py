from __future__ import annotations

import re

STOPWORDS = frozenset("""a an and are as at be by for from has have how i in is it its of on or that the this to was
what when where which who why will with you your do does did can could should would about into than then there
their they them these those been being if not no so such we our us""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    toks = [_stem(t) for t in toks]
    return [t for t in toks if t not in STOPWORDS] if drop_stopwords else toks


def _stem(tok: str) -> str:
    """Tiny suffix stripper: enough to match 'optimizers' with 'optimizer' without extra dependencies."""
    for suffix in ("ing", "ed", "es", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
            return tok[: -len(suffix)]
    return tok


def sentences(text: str) -> list[str]:
    parts = _SENT.split(re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if p.strip()]
