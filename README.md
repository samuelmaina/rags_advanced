# rags_advanced

A Retrieval-Augmented Generation (RAG) system built from scratch using Test-Driven Development (TDD).

## Roadmap

- **Module 0**: Repo setup, `pytest` TDD harness, GitHub Actions CI
- **Module 1**: Document ingestion (Markdown/text & PDF) & metadata-preserving chunking
- **Module 2**: Lexical search from scratch (TF-IDF & BM25)
- **Module 3**: Dense embeddings, cosine similarity & persistent local vector store
- **Module 4**: Hybrid search with Reciprocal Rank Fusion (RRF) & reranking
- **Module 5**: Grounded prompt assembly, citations & pluggable LLM providers (Gemini / OpenAI / Ollama)
- **Module 6**: Retrieval evaluation (Recall@K, MRR) & usable CLI

## Development Workflow

1. Create a feature branch from `main` (e.g., `git checkout -b feat/chunking`).
2. Follow **Red -> Green -> Refactor**: write failing tests in `tests/`, implement in `src/rag/`, and verify all tests pass.
3. Run the test suite:
   ```bash
   .venv/bin/pytest
   ```
4. Commit and merge back to `main` via clean commits/PRs.
