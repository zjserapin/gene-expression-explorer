# Gene Expression Explorer

A Python CLI that takes a public [GEO](https://www.ncbi.nlm.nih.gov/geo/)
dataset, runs a gene-expression analysis pipeline, and **narrates its reasoning
at each step** using Claude.

It's built like a classic data-science pipeline — `ingest → transform → model →
output` — with an LLM riding alongside to translate each step's numbers into
plain language.

```
fetch ──▶ preprocess ──▶ differential expression ──▶ cluster ──▶ visualize
  │            │                  │                      │            │
  └────────────┴──── narrator (Claude) explains each step ───────────┘
```

## What each stage does

| Stage | Module | What it does |
|---|---|---|
| Fetch | `pipeline/fetch.py` | Downloads a GEO series with GEOparse, pivots to a genes × samples matrix |
| Preprocess | `pipeline/preprocess.py` | Imputes gaps, log2-transforms, quantile-normalizes |
| Differential expression | `pipeline/differential.py` | Per-gene t-test between two groups + Benjamini-Hochberg FDR |
| Cluster | `pipeline/cluster.py` | PCA + KMeans on the most variable genes |
| Visualize | `pipeline/visualize.py` | Volcano plot, PCA scatter, top-gene heatmap (PNG) |
| Narrate | `narrator.py` | Claude explains each step from a compact summary |

## Setup (under 10 minutes)

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
cd gene-expression-explorer

# 1. Create the environment and install dependencies
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY (only needed for narration)
```

## Usage

```bash
# Simplest run — naive even split into two groups
python main.py GSE2553

# Define the case group with a regex against sample metadata
python main.py GSE2553 --group-pattern "tumor"

# Run the science without LLM narration (no API key needed)
python main.py GSE2553 --no-narrate

# Skip chart generation
python main.py GSE2553 --no-plots
```

Outputs (charts) are written to `./output/` and downloaded GEO files to
`./data/` by default — both overridable via flags or `.env`.

### Defining sample groups

Differential expression compares **two groups**. Pass `--group-pattern` with a
regex (case-insensitive); samples whose title/characteristics match become
group A ("case"), the rest become group B ("control"). Without it, the tool
falls back to an even split by sample order — fine for a quick look, but not
biologically meaningful, so set a pattern for real analysis.

## Narration: Anthropic ↔ Bedrock

Narration goes through a provider-agnostic client (`src/llm_client.py`). Swap
providers by changing `.env` only — no logic changes:

```
LLM_PROVIDER=anthropic   # personal/PoC
# LLM_PROVIDER=bedrock   # Ally production (also: pip install boto3)
```

If no key is configured (or you pass `--no-narrate`), the narrator falls back
to a deterministic text summary, so the pipeline always runs.

## Notebooks

Two executed notebooks (they render with outputs directly on GitHub):

- **[`analysis.ipynb`](analysis.ipynb)** — methodology walkthrough. The pipeline run end-to-end
  against GSE2553 (Ewing vs other sarcoma), with normalization before/after, a volcano plot, a
  top-gene heatmap, PCA, and how the pieces connect.
- **[`conclusions.ipynb`](conclusions.ipynb)** — *beyond EDA.* Three questions with defensible
  answers:
  1. **Does expression predict Ewing?** Cross-validated logistic regression → out-of-fold
     **ROC-AUC ≈ 1.0**.
  2. **Is it real biology?** Top genes map to known **EWS-FLI1 targets** (NKX2-2, DKK2, CCND1,
     CAV1, GPR64) — recovered with no prior knowledge.
  3. **Does unsupervised clustering recover it?** A **100%-pure Ewing cluster** emerges once `k`
     is large enough (k=5: 19/19), even though a naive `k=2` misses it.

## Analysis modules

Beyond the core pipeline, three modules turn description into conclusions:

| Module | What it adds |
|---|---|
| `pipeline/annotate.py` | Map probe IDs → gene symbols (via GEO platform annotation); find known markers |
| `pipeline/classify.py` | Leakage-safe cross-validated classifier — does expression *predict* a label? |
| `pipeline/cluster.py` (`cluster_concordance`) | Adjusted Rand Index — does unsupervised structure match known labels? |

## Tests

```bash
# Fast unit tests for preprocessing/normalization (no network, no API key)
pytest tests/test_preprocess.py -v

# Full end-to-end run against GSE2553 (downloads from NCBI; skips if offline)
pytest tests/test_full_pipeline.py -v

# Everything
pytest -v
```

## Project layout

```
gene-expression-explorer/
├── main.py              # CLI entry point (argparse)
├── config.py            # env vars, thresholds, provider swap
├── narrator.py          # LLM narration + fallback
├── analysis.ipynb       # methodology walkthrough
├── conclusions.ipynb    # predictive modeling + biological conclusions
├── pipeline/
│   ├── fetch.py         # GEOparse download + matrix shaping + platform annotation
│   ├── preprocess.py    # impute / log2 / quantile-normalize (pure fns)
│   ├── differential.py  # t-test + BH-FDR, group assignment
│   ├── annotate.py      # probe ID -> gene symbol, marker lookup
│   ├── classify.py      # cross-validated classifier (leakage-safe)
│   ├── cluster.py       # PCA + KMeans + cluster concordance (ARI)
│   └── visualize.py     # volcano / PCA / heatmap
├── src/llm_client.py    # Anthropic | Bedrock client
└── tests/
    ├── test_preprocess.py     # unit tests (preprocessing)
    ├── test_modeling.py       # unit tests (annotate / classify / concordance)
    └── test_full_pipeline.py  # integration test (GSE2553)
```
