import json
from pathlib import Path

import numpy as np
import pytest

from docmind import DocMind
from docmind.chunking import chunk_document
from docmind.evaluate import abstention_rate, evaluate
from docmind.generate import ABSTAIN, ExtractiveAnswerer
from docmind.loaders import Document
from docmind.retrieval import BM25Retriever, reciprocal_rank_fusion
from docmind.text import sentences, tokenize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dm():
    return DocMind(max_words=70, overlap_words=20).index(ROOT / "data" / "sample_docs")


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The optimizers are") == ["optimizer"]
    assert "the" not in tokenize("the cat")


def test_sentence_split():
    assert len(sentences("One thing. Another thing! A third? Yes.")) == 4


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(30))
    chunks = chunk_document(Document("x", text), max_words=30, overlap_words=10)
    assert len(chunks) > 3
    assert all(len(c.split()) <= 40 for c in chunks)
    assert set(chunks[0].split()) & set(chunks[1].split())  # overlap exists


def test_bm25_prefers_exact_term():
    bm = BM25Retriever().fit(["apples and oranges", "quantum chromodynamics paper", "banana bread recipe"])
    assert int(np.argmax(bm.scores("chromodynamics"))) == 1


def test_rrf_rewards_agreement():
    a, b = np.array([0.9, 0.5, 0.1]), np.array([0.8, 0.7, 0.2])
    assert int(np.argmax(reciprocal_rank_fusion([a, b]))) == 0


def test_retrieval_finds_right_document(dm):
    assert dm.search("What is weight decay?", k=1)[0]["source"] == "regularization.md"
    assert dm.search("scaled dot product attention softmax", k=1)[0]["source"] == "transformers.md"


def test_answers_are_cited_and_grounded(dm):
    ans = dm.ask("What is another name for L2 regularization?", mode="extractive")
    assert ans.confident and "weight decay" in ans.text.lower()
    assert any(f"[{n}]" in ans.text for n in range(1, 5))  # inline citation present


def test_abstains_on_out_of_scope(dm):
    ans = dm.ask("How do I bake sourdough bread?", mode="extractive")
    assert not ans.confident and ans.text == ABSTAIN


def test_evaluation_quality_thresholds(dm):
    data = json.loads((ROOT / "data" / "eval_qa.json").read_text())
    res = evaluate(dm, data["answerable"])
    assert res["hybrid"]["hit@3"] >= 0.85
    assert res["hybrid"]["mrr"] >= 0.7
    assert abstention_rate(dm, data["unanswerable"]) >= 0.8


def test_save_and_load_roundtrip(dm, tmp_path):
    path = tmp_path / "i.index"
    dm.save(path)
    again = DocMind.load(path)
    assert again.search("Brier score", k=1)[0]["chunk_id"] == dm.search("Brier score", k=1)[0]["chunk_id"]
