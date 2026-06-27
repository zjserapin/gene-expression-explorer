"""
Unit tests for the preprocessing / normalization functions.

These are pure-function tests: no network, no GEO download, no API key. They
pin down the math so a refactor can't silently change normalization behavior.
"""

import numpy as np
import pandas as pd
import pytest

from pipeline import preprocess


@pytest.fixture
def linear_matrix() -> pd.DataFrame:
    """Small genes-x-samples matrix on a linear (un-logged) scale."""
    return pd.DataFrame(
        {
            "S1": [10.0, 200.0, 4000.0, 50.0],
            "S2": [12.0, 180.0, 4200.0, 55.0],
            "S3": [9.0, 210.0, 3900.0, 48.0],
        },
        index=["geneA", "geneB", "geneC", "geneD"],
    )


def test_looks_log_scaled_detects_linear(linear_matrix):
    assert preprocess.looks_log_scaled(linear_matrix) is False


def test_looks_log_scaled_detects_log():
    logged = pd.DataFrame({"S1": [1.0, 3.0, 12.0], "S2": [2.0, 4.0, 11.0]})
    assert preprocess.looks_log_scaled(logged) is True


def test_log2_transform_matches_formula(linear_matrix):
    out = preprocess.log2_transform(linear_matrix)
    expected = np.log2(linear_matrix + 1.0)
    pd.testing.assert_frame_equal(out, expected)


def test_log2_transform_clips_negatives():
    df = pd.DataFrame({"S1": [-5.0, 0.0, 7.0]})
    out = preprocess.log2_transform(df)
    # -5 clipped to 0 -> log2(1) == 0; 0 -> 0; 7 -> log2(8) == 3
    assert out["S1"].tolist() == [0.0, 0.0, 3.0]


def test_drop_empty_genes_removes_all_nan_rows():
    df = pd.DataFrame(
        {"S1": [1.0, np.nan, 3.0], "S2": [2.0, np.nan, 4.0]},
        index=["g1", "g2", "g3"],
    )
    out = preprocess.drop_empty_genes(df)
    assert list(out.index) == ["g1", "g3"]


def test_impute_missing_fills_with_row_mean():
    df = pd.DataFrame(
        {"S1": [10.0, 1.0], "S2": [np.nan, 3.0], "S3": [20.0, 5.0]},
        index=["g1", "g2"],
    )
    out = preprocess.impute_missing(df)
    # g1 row mean of [10, 20] == 15 fills the gap.
    assert out.loc["g1", "S2"] == 15.0
    assert not out.isna().any().any()


def test_quantile_normalize_equalizes_distributions(linear_matrix):
    out = preprocess.quantile_normalize(linear_matrix)
    sorted_cols = [sorted(out[c].tolist()) for c in out.columns]
    # After quantile normalization every column has the same sorted values.
    for col in sorted_cols[1:]:
        assert np.allclose(col, sorted_cols[0])


def test_quantile_normalize_preserves_rank_order(linear_matrix):
    out = preprocess.quantile_normalize(linear_matrix)
    for col in linear_matrix.columns:
        original_rank = linear_matrix[col].rank().tolist()
        new_rank = out[col].rank().tolist()
        assert original_rank == new_rank


def test_filter_low_variance_keeps_top_n(linear_matrix):
    out = preprocess.filter_low_variance(linear_matrix, n_top=2)
    assert len(out) == 2
    # geneC (≈thousands) and geneB have the highest variance.
    assert "geneC" in out.index


def test_filter_low_variance_noop_when_n_exceeds_genes(linear_matrix):
    out = preprocess.filter_low_variance(linear_matrix, n_top=999)
    pd.testing.assert_frame_equal(out, linear_matrix)


def test_preprocess_orchestrator_summary(linear_matrix):
    clean, summary = preprocess.preprocess(linear_matrix)
    assert summary["n_genes_in"] == 4
    assert summary["n_samples"] == 3
    assert summary["applied_log2"] is True  # linear input -> log applied
    assert summary["applied_quantile_norm"] is True
    assert clean.shape[1] == 3
    assert not clean.isna().any().any()
