"""
annotate.py — Map probe IDs to human gene symbols.

The expression matrix is indexed by platform probe IDs (e.g. "1", "2", ...),
which are meaningless on their own. The platform (GPL) annotation table maps
each probe to a gene symbol, which is what lets us connect a statistical hit
back to known biology.
"""

from __future__ import annotations

import pandas as pd


def build_symbol_map(
    annotation: pd.DataFrame, id_col: str = "ID", symbol_col: str = "Symbol"
) -> dict[str, str]:
    """Return {probe_id (str): gene_symbol} from a GPL annotation table.

    Probes with a missing/blank symbol are skipped. IDs are stringified so the
    map keys line up with a stringified matrix index regardless of dtype.
    """
    if annotation.empty or symbol_col not in annotation.columns:
        return {}
    mapping: dict[str, str] = {}
    for probe_id, symbol in zip(annotation[id_col], annotation[symbol_col]):
        if pd.notna(symbol) and str(symbol).strip():
            mapping[str(probe_id)] = str(symbol).strip()
    return mapping


def annotate_results(
    de_results: pd.DataFrame, symbol_map: dict[str, str], gene_col: str = "gene"
) -> pd.DataFrame:
    """Add a `symbol` column to a differential-expression results frame.
    Unmapped probes get an empty string."""
    out = de_results.copy()
    symbols = out[gene_col].astype(str).map(symbol_map).fillna("")
    out.insert(1, "symbol", symbols)
    return out


def find_markers(
    de_results: pd.DataFrame, markers: list[str], symbol_col: str = "symbol"
) -> pd.DataFrame:
    """Filter results to a set of known marker gene symbols (case-insensitive).
    Used to check whether canonical markers surface among significant hits."""
    if symbol_col not in de_results.columns:
        raise ValueError("Results must be annotated first (call annotate_results).")
    wanted = {m.upper() for m in markers}
    mask = de_results[symbol_col].str.upper().isin(wanted)
    return de_results[mask]
