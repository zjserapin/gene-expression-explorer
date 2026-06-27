"""
cluster.py — Group samples by their overall expression profile.

Two steps the DS eye will recognize: PCA to compress thousands of genes into
two dimensions we can plot, then KMeans to label clusters in that space.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from pipeline.preprocess import filter_low_variance


@dataclass
class ClusterResult:
    """Outputs of the clustering step, ready for plotting or narration."""

    coords: pd.DataFrame          # samples x [PC1, PC2, cluster]
    explained_variance: list[float]
    summary: dict


def cluster_samples(
    matrix: pd.DataFrame, n_top_genes: int = 500, n_clusters: int = 2
) -> ClusterResult:
    """Reduce to top variable genes, project with PCA, then KMeans.

    `matrix` is genes x samples. We transpose so samples are the rows being
    clustered. k is capped at the number of samples.
    """
    top = filter_low_variance(matrix, n_top_genes)
    sample_by_gene = top.transpose()  # samples x genes

    scaled = StandardScaler().fit_transform(sample_by_gene)

    n_components = min(2, scaled.shape[0], scaled.shape[1])
    pca = PCA(n_components=n_components)
    projected = pca.fit_transform(scaled)

    k = min(n_clusters, scaled.shape[0])
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)

    coords = pd.DataFrame(
        projected,
        index=sample_by_gene.index,
        columns=[f"PC{i + 1}" for i in range(n_components)],
    )
    coords["cluster"] = labels

    explained = [float(v) for v in pca.explained_variance_ratio_]
    cluster_sizes = coords["cluster"].value_counts().sort_index().to_dict()
    summary = {
        "n_samples": int(scaled.shape[0]),
        "n_genes_used": int(top.shape[0]),
        "n_clusters": int(k),
        "cluster_sizes": {int(c): int(n) for c, n in cluster_sizes.items()},
        "explained_variance": explained,
        "explained_variance_total": float(sum(explained)),
    }
    return ClusterResult(coords, explained, summary)


def cluster_concordance(cluster_labels, true_labels) -> dict:
    """How well does an unsupervised clustering line up with known labels?

    Adjusted Rand Index (ARI) measures agreement between two labelings,
    corrected for chance: 1.0 is perfect, ~0.0 is no better than random. A high
    ARI means the clusters we found *without* labels recover a real grouping —
    strong evidence the structure is biological, not an artifact.
    """
    ari = float(adjusted_rand_score(true_labels, cluster_labels))
    contingency = pd.crosstab(
        pd.Series(list(true_labels), name="true_label"),
        pd.Series(list(cluster_labels), name="cluster"),
    )
    return {
        "adjusted_rand_index": round(ari, 4),
        "contingency": contingency,
    }
