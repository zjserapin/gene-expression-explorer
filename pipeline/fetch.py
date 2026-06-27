"""
fetch.py — Download a GEO series and shape it into a clean matrix + metadata.

GEOparse pulls a GSE record (a "series") from NCBI GEO. A series bundles many
samples (GSMs). We pivot those into one matrix: genes x samples.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd


@dataclass
class GEOData:
    """Everything downstream steps need from a fetched dataset."""

    accession: str
    matrix: pd.DataFrame           # genes (rows) x samples (cols)
    sample_metadata: pd.DataFrame  # samples (rows) x characteristics (cols)
    annotation: pd.DataFrame       # platform table: probe ID -> gene symbol, etc.
    summary: dict


def fetch_dataset(accession: str, data_dir: str, value_col: str = "VALUE") -> GEOData:
    """Fetch a GEO series and return a genes-x-samples matrix plus metadata.

    `value_col` is the per-sample column GEOparse exposes for expression
    intensity; "VALUE" is the GEO standard.
    """
    import GEOparse

    os.makedirs(data_dir, exist_ok=True)
    gse = GEOparse.get_GEO(geo=accession, destdir=data_dir, silent=True)

    matrix = gse.pivot_samples(value_col)
    matrix.index.name = "gene"

    sample_metadata = _build_sample_metadata(gse)
    annotation = _build_annotation(gse)

    summary = {
        "accession": accession,
        "title": gse.metadata.get("title", ["(no title)"])[0],
        "n_genes": int(matrix.shape[0]),
        "n_samples": int(matrix.shape[1]),
        "platform": list(gse.gpls.keys()),
        "has_gene_symbols": "Symbol" in annotation.columns,
    }
    return GEOData(accession, matrix, sample_metadata, annotation, summary)


def _build_annotation(gse) -> pd.DataFrame:
    """Pull the platform (GPL) annotation table so we can later map probe IDs
    to gene symbols. Returns the first platform's table, or an empty frame if
    the series carries no platform record."""
    if not gse.gpls:
        return pd.DataFrame()
    return next(iter(gse.gpls.values())).table


def _build_sample_metadata(gse) -> pd.DataFrame:
    """Flatten each GSM's title + characteristics into one row."""
    rows = {}
    for gsm_name, gsm in gse.gsms.items():
        row = {"title": gsm.metadata.get("title", [""])[0]}
        for i, char in enumerate(gsm.metadata.get("characteristics_ch1", [])):
            row[f"characteristic_{i}"] = char
        rows[gsm_name] = row
    return pd.DataFrame.from_dict(rows, orient="index")
