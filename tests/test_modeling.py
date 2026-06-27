"""
Unit tests for the analysis modules: annotation, classification, concordance.

All synthetic and deterministic — no network, no API key. We build a matrix
with a few genes that cleanly separate two groups, then assert the model and
the metrics recover that planted signal.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline import annotate, classify, cluster


@pytest.fixture
def separable_data():
    """20 samples, 50 genes. Genes 0-4 are strongly higher in group A; the rest
    are noise. Returns (matrix genes x samples, labels)."""
    rng = np.random.default_rng(0)
    n_per_group, n_genes, n_signal = 10, 50, 5

    noise = rng.normal(0, 1, size=(n_genes, 2 * n_per_group))
    matrix = pd.DataFrame(
        noise,
        index=[str(i) for i in range(n_genes)],
        columns=[f"S{i}" for i in range(2 * n_per_group)],
    )
    # Lift signal genes in group A (first half of the columns).
    matrix.iloc[:n_signal, :n_per_group] += 5.0
    labels = [1] * n_per_group + [0] * n_per_group
    return matrix, labels


# --- annotation ---

def test_build_symbol_map_skips_blanks():
    ann = pd.DataFrame(
        {"ID": [1, 2, 3], "Symbol": ["CD99", None, "  "]}
    )
    mapping = annotate.build_symbol_map(ann)
    assert mapping == {"1": "CD99"}


def test_build_symbol_map_empty_annotation():
    assert annotate.build_symbol_map(pd.DataFrame()) == {}


def test_annotate_results_adds_symbol_column():
    de = pd.DataFrame({"gene": ["1", "2", "9"], "log2fc": [2.0, -1.0, 0.5]})
    out = annotate.annotate_results(de, {"1": "CD99", "2": "NKX2-2"})
    assert list(out["symbol"]) == ["CD99", "NKX2-2", ""]


def test_find_markers_is_case_insensitive():
    de = pd.DataFrame({"gene": ["1", "2"], "symbol": ["CD99", "FLI1"]})
    hits = annotate.find_markers(de, ["cd99"])
    assert list(hits["gene"]) == ["1"]


# --- classification ---

def test_classifier_recovers_planted_signal(separable_data):
    matrix, labels = separable_data
    result = classify.evaluate_classifier(matrix, labels, n_top_genes=50, n_splits=4)
    # Cleanly separable data -> near-perfect out-of-fold AUC.
    assert result.auc > 0.95
    assert result.n_pos == 10 and result.n_neg == 10
    # A signal gene (ids 0-4) should rank among the top coefficients.
    top5 = set(result.top_features.head(5)["gene"])
    assert top5 & {"0", "1", "2", "3", "4"}


def test_classifier_requires_two_per_class():
    matrix = pd.DataFrame(np.random.rand(10, 4), columns=list("ABCD"))
    with pytest.raises(ValueError):
        classify.evaluate_classifier(matrix, [1, 0, 0, 0], n_top_genes=10)


def test_classifier_caps_folds_by_minority_class(separable_data):
    matrix, labels = separable_data
    # Ask for more folds than the minority class can support; should not error.
    result = classify.evaluate_classifier(matrix, labels, n_top_genes=50, n_splits=20)
    assert result.summary["cv_folds"] <= 10


# --- cluster concordance ---

def test_concordance_perfect_match():
    out = cluster.cluster_concordance([0, 0, 1, 1], [True, True, False, False])
    assert out["adjusted_rand_index"] == 1.0


def test_concordance_random_is_near_zero():
    rng = np.random.default_rng(1)
    truth = [0, 1] * 25
    rand_clusters = rng.integers(0, 2, size=50).tolist()
    out = cluster.cluster_concordance(rand_clusters, truth)
    assert abs(out["adjusted_rand_index"]) < 0.3
