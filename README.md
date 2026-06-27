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

## Detailed walkthrough

For a full methodology tour — the pipeline run end-to-end against GSE2553 with real outputs,
plots, and interpretation — see **[`analysis.ipynb`](analysis.ipynb)**. It splits the 181 sarcoma
samples into Ewing (19) vs other (162) and recovers a clear differential-expression signal
(1,641 genes at FDR < 0.05), with a section on caveats and how the pieces connect.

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
├── pipeline/
│   ├── fetch.py         # GEOparse download + matrix shaping
│   ├── preprocess.py    # impute / log2 / quantile-normalize (pure fns)
│   ├── differential.py  # t-test + BH-FDR, group assignment
│   ├── cluster.py       # PCA + KMeans
│   └── visualize.py     # volcano / PCA / heatmap
├── src/llm_client.py    # Anthropic | Bedrock client
└── tests/
    ├── test_preprocess.py     # unit tests
    └── test_full_pipeline.py  # integration test (GSE2553)
```
