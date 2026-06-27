"""
End-to-end test against a small, known public dataset (GSE2553).

This is an integration test: it actually downloads from NCBI GEO. If the
network is unavailable (offline, CI without egress, NCBI hiccup), the test
skips rather than fails — it verifies wiring, not internet weather.

Narration runs in deterministic fallback mode (provider="none"), so no
ANTHROPIC_API_KEY is needed.
"""

import os
import tempfile

import pytest

from config import Config
from narrator import Narrator
from pipeline import cluster, differential, fetch, preprocess, visualize

ACCESSION = "GSE2553"


@pytest.fixture(scope="module")
def geo_data():
    """Fetch the dataset once for the module; skip cleanly if offline."""
    tmp = tempfile.mkdtemp(prefix="gex_test_")
    try:
        return fetch.fetch_dataset(ACCESSION, tmp)
    except Exception as exc:
        pytest.skip(f"Could not fetch {ACCESSION} (network?): {exc}")


def test_fetch_shapes(geo_data):
    assert geo_data.accession == ACCESSION
    assert geo_data.matrix.shape[0] > 100        # plenty of genes/probes
    assert geo_data.matrix.shape[1] >= 4         # enough samples to split
    assert geo_data.summary["n_samples"] == geo_data.matrix.shape[1]


def test_full_pipeline_runs(geo_data):
    config = Config()
    config.llm_provider = "none"  # deterministic fallback narration
    narrator = Narrator(config)

    # Preprocess
    clean, pp_summary = preprocess.preprocess(geo_data.matrix)
    assert clean.shape[1] == geo_data.matrix.shape[1]
    assert not clean.isna().any().any()
    assert isinstance(narrator.narrate("preprocess", pp_summary), str)

    # Differential expression (naive even split is fine for an integration check)
    samples = list(clean.columns)
    group_a, group_b, _ = differential.assign_groups(
        geo_data.sample_metadata, samples, pattern=None
    )
    de_results, de_summary = differential.differential_expression(
        clean, group_a, group_b
    )
    expected_cols = {"gene", "log2fc", "p_value", "p_adj", "significant"}
    assert expected_cols.issubset(de_results.columns)
    assert de_summary["n_genes_tested"] == len(de_results)
    assert (de_results["p_adj"] >= 0).all() and (de_results["p_adj"] <= 1).all()

    # Clustering
    clusters = cluster.cluster_samples(clean, n_top_genes=200, n_clusters=2)
    assert clusters.coords.shape[0] == len(samples)
    assert "cluster" in clusters.coords.columns

    # Visualization -> files on disk
    out_dir = tempfile.mkdtemp(prefix="gex_out_")
    volcano = visualize.plot_volcano(de_results, out_dir)
    pca = visualize.plot_pca(clusters, out_dir)
    assert os.path.exists(volcano)
    assert os.path.exists(pca)
