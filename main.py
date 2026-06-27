"""
main.py — CLI entry point.

Orchestration only. Each stage lives in its own module; this file just wires
them together and prints the narrator's commentary between steps.

Usage:
    python main.py GSE2553
    python main.py GSE2553 --group-pattern "tumor" --no-narrate
"""

from __future__ import annotations

import argparse
import sys

from config import Config
from narrator import Narrator
from pipeline import cluster, differential, fetch, preprocess, visualize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a GEO gene-expression pipeline and narrate each step."
    )
    parser.add_argument("accession", help="GEO series accession, e.g. GSE2553")
    parser.add_argument(
        "--group-pattern",
        default=None,
        help="Regex matched against sample metadata to define group A (case). "
        "Without it, samples are split evenly by order (naive).",
    )
    parser.add_argument("--output-dir", default=None, help="Override output dir.")
    parser.add_argument("--data-dir", default=None, help="Override download dir.")
    parser.add_argument(
        "--no-narrate", action="store_true", help="Skip LLM narration."
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip chart generation."
    )
    return parser.parse_args()


def _print_step(title: str, narration: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print(narration)


def run(args: argparse.Namespace) -> int:
    config = Config()
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.data_dir:
        config.data_dir = args.data_dir
    if args.no_narrate:
        config.llm_provider = "none"  # forces narrator into fallback mode

    narrator = Narrator(config)

    # --- 1. Fetch ---
    print(f"Fetching {args.accession} ...")
    geo = fetch.fetch_dataset(args.accession, config.data_dir)
    _print_step("STEP 1 — DATA FETCH", narrator.narrate("fetch", geo.summary))

    # --- 2. Preprocess ---
    clean, pp_summary = preprocess.preprocess(geo.matrix)
    _print_step(
        "STEP 2 — PREPROCESSING & NORMALIZATION",
        narrator.narrate("preprocess", pp_summary),
    )

    # --- 3. Differential expression ---
    samples = list(clean.columns)
    group_a, group_b, method = differential.assign_groups(
        geo.sample_metadata, samples, args.group_pattern
    )
    print(f"\nGrouping: {method} -> {len(group_a)} vs {len(group_b)} samples.")
    de_results, de_summary = differential.differential_expression(
        clean, group_a, group_b, config.fdr_threshold, config.log2fc_threshold
    )
    de_summary["grouping_method"] = method
    _print_step(
        "STEP 3 — DIFFERENTIAL EXPRESSION",
        narrator.narrate("differential", de_summary),
    )

    # --- 4. Cluster ---
    clusters = cluster.cluster_samples(clean, config.n_top_genes, config.n_clusters)
    _print_step("STEP 4 — CLUSTERING", narrator.narrate("cluster", clusters.summary))

    # --- 5. Visualize ---
    if not args.no_plots:
        top_genes = [r["gene"] for r in de_summary["top_genes"]]
        paths = {
            "volcano": visualize.plot_volcano(de_results, config.output_dir, config.fdr_threshold),
            "pca": visualize.plot_pca(clusters, config.output_dir),
        }
        if top_genes:
            paths["heatmap"] = visualize.plot_heatmap(clean, top_genes, config.output_dir)
        viz_summary = {"plots_written": paths}
        _print_step("STEP 5 — VISUALIZATION", narrator.narrate("visualize", viz_summary))

    print(f"\nDone. Outputs in {config.output_dir}/")
    return 0


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
