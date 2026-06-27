"""
differential.py — Find genes that differ between two sample groups.

The model is the classic two-group comparison: for each gene, run a t-test
between group A ("case") and group B ("control"), then correct for testing
thousands of genes at once with Benjamini-Hochberg FDR.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def assign_groups(
    sample_metadata: pd.DataFrame, samples: list[str], pattern: str | None
) -> tuple[list[str], list[str], str]:
    """Split samples into (group_a, group_b).

    If `pattern` is given, samples whose title/characteristics match it (case
    -insensitive regex) are group A and the rest are group B. With no pattern,
    fall back to an even split by sample order — naive, but keeps the pipeline
    runnable for a quick look. Returns (group_a, group_b, method_description).
    """
    if pattern:
        regex = re.compile(pattern, re.IGNORECASE)
        searchable = sample_metadata.astype(str).agg(" ".join, axis=1)
        group_a = [s for s in samples if s in searchable.index and regex.search(searchable[s])]
        group_b = [s for s in samples if s not in group_a]
        method = f"pattern match on '{pattern}'"
    else:
        midpoint = len(samples) // 2
        group_a, group_b = samples[:midpoint], samples[midpoint:]
        method = "naive even split by sample order (no --group-pattern given)"
    return group_a, group_b, method


def differential_expression(
    matrix: pd.DataFrame,
    group_a: list[str],
    group_b: list[str],
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Per-gene t-test between two groups with BH-FDR correction.

    Assumes `matrix` is on a log2 scale (so a difference of means is already a
    log2 fold change). Returns a results frame sorted by adjusted p-value and
    a summary dict.
    """
    if len(group_a) < 2 or len(group_b) < 2:
        raise ValueError("Each group needs at least 2 samples for a t-test.")

    a = matrix[group_a].to_numpy()
    b = matrix[group_b].to_numpy()

    t_stat, p_value = stats.ttest_ind(a, b, axis=1, equal_var=False, nan_policy="omit")
    mean_a = np.nanmean(a, axis=1)
    mean_b = np.nanmean(b, axis=1)
    log2fc = mean_a - mean_b

    # Guard against genes where the t-test returned NaN (e.g. zero variance).
    p_value = np.nan_to_num(p_value, nan=1.0)
    _, p_adj, _, _ = multipletests(p_value, method="fdr_bh")

    results = pd.DataFrame(
        {
            "gene": matrix.index,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "log2fc": log2fc,
            "t_stat": t_stat,
            "p_value": p_value,
            "p_adj": p_adj,
        }
    )
    results["significant"] = (results["p_adj"] < fdr_threshold) & (
        results["log2fc"].abs() >= log2fc_threshold
    )
    results = results.sort_values("p_adj").reset_index(drop=True)

    sig = results[results["significant"]]
    summary = {
        "n_genes_tested": int(len(results)),
        "n_group_a": len(group_a),
        "n_group_b": len(group_b),
        "fdr_threshold": fdr_threshold,
        "log2fc_threshold": log2fc_threshold,
        "n_significant": int(len(sig)),
        "n_upregulated": int((sig["log2fc"] > 0).sum()),
        "n_downregulated": int((sig["log2fc"] < 0).sum()),
        "top_genes": sig.head(10)[["gene", "log2fc", "p_adj"]].to_dict("records"),
    }
    return results, summary
