# DocMind 📚

[![CI](https://github.com/amrutaiti10-coder/docmind/actions/workflows/ci.yml/badge.svg)](https://github.com/amrutaiti10-coder/docmind/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A **retrieval-augmented generation (RAG)** system that answers questions about your own documents with
**citations**, and **refuses to answer** when the evidence isn't there. It runs fully offline by default and
can optionally use Claude as the generator.

The retrieval stack is implemented from scratch (BM25, LSA embeddings, reciprocal-rank fusion) rather than
hidden behind a framework, and it ships with an evaluation harness so quality is measured, not assumed.

## Architecture

```
 .txt/.md/.pdf ─► sentence-aware chunking (overlap) ─► ┌─ BM25 (lexical)        ─┐
                                                        └─ Dense (LSA / SBERT)   ─┴► Reciprocal Rank Fusion ─► top-k
 question ─────────────────────────────────────────────────────────────────────────────────────────────────────────┘
 top-k chunks ─► Extractive answerer (offline)  ─┐
              └► Claude answerer (optional)     ─┴► answer + [n] citations, or abstain
```

## Evaluation (19 labelled questions + 5 out-of-scope, bundled sample corpus)

```
method    hit@1  hit@3    MRR
bm25      0.947  1.000  0.974
dense     0.947  0.947  0.961
hybrid    0.947  1.000  0.974

extractive answers containing the gold evidence: 94.7%
abstention on out-of-scope questions: 100.0%
```

Reproduce with `python -m docmind.evaluate`. The sample corpus is small (6 short documents, 16 chunks), so
the three retrievers score similarly; swap in your own documents and QA file to see where hybrid search
separates from either method alone. The harness is built for exactly that comparison.

## Features

- **Hybrid retrieval**: BM25 for exact terms plus dense retrieval for meaning, fused with RRF (no score-scale tuning)
- **Sentence-aware chunking** with overlap, so facts spanning a boundary survive
- **Grounded answers with inline citations** `[1] [2]` mapped to file and chunk
- **Abstention**: a coverage check refuses out-of-scope questions instead of hallucinating
- **Pluggable generator**: offline extractive mode, or Claude via `ANTHROPIC_API_KEY` (`pip install -e ".[llm]"`)
- **Pluggable embeddings**: LSA by default (zero downloads); `--dense sbert` for sentence-transformers
- **PDF support**, persistent index, CLI, and a Streamlit UI
- **10 tests** covering chunking, ranking, abstention, evaluation thresholds and index persistence

## Quick start

```bash
git clone https://github.com/amrutaiti10-coder/docmind && cd docmind
pip install -e ".[dev,ui]"

docmind index data/sample_docs
docmind ask "Why does Adam use a bias correction term?"
```

```
Adam combines momentum with per-parameter adaptive learning rates by tracking both the first and second
moments of the gradients. [1] Adam includes a bias correction term because its moment estimates start at zero. [1]

  [1] optimization.md  (chunk 5, score 0.0328)
  [2] rag.md  (chunk 7, score 0.0323)
```

```bash
docmind ask "Who painted the Mona Lisa?"
# I couldn't find a reliable answer to that in the indexed documents.

docmind index ~/my_papers --dense sbert   # use your own PDFs
streamlit run app.py                      # web UI with file upload
pytest -q
```

To use an LLM for fluent answers: `pip install -e ".[llm]"`, set `ANTHROPIC_API_KEY`, and run with `--mode llm`
(model configurable through `DOCMIND_MODEL`). The model only sees the retrieved passages and is instructed
to cite them or abstain.

## Project structure

```
src/docmind/
├── loaders.py     # txt / md / pdf
├── chunking.py    # sentence-aware sliding window
├── retrieval.py   # BM25, dense retriever, reciprocal rank fusion
├── generate.py    # extractive + LLM answerers, abstention logic
├── pipeline.py    # DocMind: index / search / ask / save / load
├── evaluate.py    # hit@k, MRR, answer-evidence rate, abstention rate
└── cli.py
app.py             # Streamlit UI
data/              # sample corpus + labelled QA set
```

## Limitations and next steps

LSA captures only corpus-local semantics; transformer embeddings (`--dense sbert`) will do better on
paraphrases. Next: cross-encoder re-ranking, query rewriting, and a larger benchmark.

## License

MIT
