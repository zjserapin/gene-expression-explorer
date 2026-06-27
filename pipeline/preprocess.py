"""
preprocess.py — Clean and normalize an expression matrix.

Convention used throughout the pipeline:
    rows    = genes / probes  (index)
    columns = samples         (GSM ids)

Every function here is pure: same input -> same output, no I/O, no network.
That is what makes them straightforward to unit test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def drop_empty_genes(matrix: pd.DataFrame) -> pd.DataFrame:
    """Drop genes (rows) that are entirely missing."""
    return matrix.dropna(how="all")


def impute_missing(matrix: pd.DataFrame) -> pd.DataFrame:
    """Fill remaining gaps with each gene's row mean.

    A gene measured in most samples but missing in a few is more useful kept
    (imputed) than dropped. Genes still fully missing after the row-mean fill
    are dropped, since there is nothing to impute from.
    """
    row_means = matrix.mean(axis=1)
    filled = matrix.apply(lambda row: row.fillna(row_means[row.name]), axis=1)
    return filled.dropna(how="all")


def looks_log_scaled(matrix: pd.DataFrame) -> bool:
    """Heuristic: microarray intensities on a linear scale span into the
    thousands, while log-scaled data rarely exceeds ~20. If the max value is
    small, assume it is already log-scaled and skip the transform."""
    return float(np.nanmax(matrix.to_numpy())) < 50.0


def log2_transform(matrix: pd.DataFrame) -> pd.DataFrame:
    """Apply log2(x + 1). Negatives are clipped to 0 first so the log is
    defined; the +1 keeps zeros mapping to zero."""
    clipped = matrix.clip(lower=0)
    return np.log2(clipped + 1.0)


def quantile_normalize(matrix: pd.DataFrame) -> pd.DataFrame:
    """Force every sample (column) to share the same value distribution.

    Standard quantile normalization: rank values within each column, replace
    each rank with the mean of that rank across all columns. Removes
    technical differences in overall signal level between samples.
    """
    ranked = matrix.rank(method="first")
    sorted_means = pd.DataFrame(
        np.sort(matrix.to_numpy(), axis=0), index=matrix.index, columns=matrix.columns
    ).mean(axis=1)
    rank_to_value = {i + 1: val for i, val in enumerate(sorted_means.to_numpy())}
    return ranked.apply(lambda col: col.map(rank_to_value))


def filter_low_variance(matrix: pd.DataFrame, n_top: int) -> pd.DataFrame:
    """Keep only the `n_top` most variable genes.

    Genes that barely change across samples carry little signal for
    clustering or differential testing. If `n_top` exceeds the gene count,
    the matrix is returned unchanged.
    """
    if n_top >= len(matrix):
        return matrix
    variances = matrix.var(axis=1).sort_values(ascending=False)
    keep = variances.head(n_top).index
    return matrix.loc[keep]


def preprocess(matrix: pd.DataFrame, log_transform: bool = True) -> tuple[pd.DataFrame, dict]:
    """Full preprocessing pass. Returns the cleaned matrix and a summary dict
    suitable for narration."""
    n_genes_in, n_samples = matrix.shape

    clean = drop_empty_genes(matrix)
    clean = impute_missing(clean)

    already_log = looks_log_scaled(clean)
    applied_log = bool(log_transform and not already_log)
    if applied_log:
        clean = log2_transform(clean)

    clean = quantile_normalize(clean)

    summary = {
        "n_genes_in": int(n_genes_in),
        "n_genes_out": int(clean.shape[0]),
        "n_genes_dropped": int(n_genes_in - clean.shape[0]),
        "n_samples": int(n_samples),
        "already_log_scaled": bool(already_log),
        "applied_log2": applied_log,
        "applied_quantile_norm": True,
    }
    return clean, summary
