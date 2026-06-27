"""
visualize.py — Turn pipeline results into PNG charts.

Uses matplotlib's non-interactive "Agg" backend so plots render to file with
no display attached (works in tests, servers, CI).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from pipeline.cluster import ClusterResult  # noqa: E402


def plot_volcano(
    de_results: pd.DataFrame, output_dir: str, fdr_threshold: float = 0.05
) -> str:
    """Volcano plot: log2 fold change (x) vs -log10 adjusted p-value (y).
    Significant genes are highlighted."""
    os.makedirs(output_dir, exist_ok=True)
    df = de_results.copy()
    df["neg_log10_padj"] = -np.log10(df["p_adj"].clip(lower=1e-300))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        df.loc[~df["significant"], "log2fc"],
        df.loc[~df["significant"], "neg_log10_padj"],
        s=8, c="lightgray", label="ns",
    )
    ax.scatter(
        df.loc[df["significant"], "log2fc"],
        df.loc[df["significant"], "neg_log10_padj"],
        s=10, c="crimson", label="significant",
    )
    ax.axhline(-np.log10(fdr_threshold), ls="--", c="black", lw=0.8)
    ax.set_xlabel("log2 fold change (group A vs B)")
    ax.set_ylabel("-log10 adjusted p-value")
    ax.set_title("Differential expression — volcano plot")
    ax.legend()
    path = os.path.join(output_dir, "volcano.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_pca(cluster_result: ClusterResult, output_dir: str) -> str:
    """Scatter of samples in PC1/PC2 space, colored by KMeans cluster."""
    os.makedirs(output_dir, exist_ok=True)
    coords = cluster_result.coords
    fig, ax = plt.subplots(figsize=(7, 6))

    y = coords["PC2"] if "PC2" in coords else np.zeros(len(coords))
    scatter = ax.scatter(coords["PC1"], y, c=coords["cluster"], cmap="viridis", s=60)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2" if "PC2" in coords else "")
    ax.set_title("Sample clustering — PCA projection")
    ax.legend(*scatter.legend_elements(), title="cluster")
    path = os.path.join(output_dir, "pca_clusters.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_heatmap(
    matrix: pd.DataFrame, top_genes: list[str], output_dir: str
) -> str:
    """Clustered heatmap of the top differentially expressed genes across
    samples."""
    os.makedirs(output_dir, exist_ok=True)
    present = [g for g in top_genes if g in matrix.index]
    subset = matrix.loc[present] if present else matrix.head(20)

    grid = sns.clustermap(
        subset, cmap="vlag", z_score=0, figsize=(10, 8), xticklabels=True
    )
    path = os.path.join(output_dir, "heatmap_top_genes.png")
    grid.savefig(path, dpi=120)
    plt.close(grid.fig)
    return path
