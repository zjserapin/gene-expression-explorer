# CLAUDE.md — Gene Expression Explorer

Inherits global rules from `/Users/zacharyserapin/Projects/CLAUDE.md`.

## Project Context
A Python CLI that takes a public GEO accession (e.g. `GSE2553`), runs a gene
-expression pipeline (fetch → preprocess → differential expression → cluster →
visualize), and narrates each step in plain language via Claude.

The pipeline and the narration are deliberately decoupled: every step returns a
structured summary dict, and the narrator consumes those dicts. The science
runs fully offline once data is fetched; narration is an optional layer.

## Key Files
- `main.py` — CLI entry point / orchestration (argparse)
- `config.py` — all config + the Anthropic↔Bedrock swap
- `narrator.py` — LLM narration with a deterministic fallback
- `pipeline/` — one module per stage (fetch, preprocess, differential, cluster, visualize)
- `src/llm_client.py` — provider-agnostic LLM client

## Conventions
- Expression matrices are **genes (rows) × samples (columns)** everywhere.
- Preprocessing functions are pure (no I/O) — that's what `tests/test_preprocess.py` pins down.
- Differential expression assumes log2-scaled input (mean difference = log2 fold change).

## Ally PoC?
[ ] Not tagged as an Ally PoC, but follows the Bedrock↔Anthropic swap pattern so it ports cleanly.
