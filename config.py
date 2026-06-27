"""
config.py — All configuration in one place.

LLM provider swaps between Anthropic API (personal/PoC) and AWS Bedrock
(Ally production) by changing env vars only. No logic file imports a client
directly — they go through src/llm_client.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Runtime settings, populated from environment variables."""

    # --- LLM (narration) ---
    # "anthropic" for PoC, "bedrock" for Ally production.
    llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic")
    llm_model: str = os.getenv("LLM_MODEL", "claude-opus-4-8")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")

    # Bedrock (Ally production only)
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    bedrock_model_id: str = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-opus-4-8")

    # --- Pipeline settings ---
    # Where downloaded GEO files and generated plots land.
    data_dir: str = os.getenv("GEX_DATA_DIR", "./data")
    output_dir: str = os.getenv("GEX_OUTPUT_DIR", "./output")

    # Differential expression thresholds.
    fdr_threshold: float = float(os.getenv("GEX_FDR_THRESHOLD", "0.05"))
    log2fc_threshold: float = float(os.getenv("GEX_LOG2FC_THRESHOLD", "1.0"))

    # Clustering: number of top variable genes to cluster on, and k for KMeans.
    n_top_genes: int = int(os.getenv("GEX_N_TOP_GENES", "500"))
    n_clusters: int = int(os.getenv("GEX_N_CLUSTERS", "2"))

    def validate(self) -> None:
        """Fail fast if narration is requested without credentials."""
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY required when LLM_PROVIDER=anthropic"
            )

    @property
    def narration_available(self) -> bool:
        """True when we have what we need to call the LLM."""
        if self.llm_provider == "anthropic":
            return bool(self.anthropic_api_key)
        return self.llm_provider == "bedrock"
