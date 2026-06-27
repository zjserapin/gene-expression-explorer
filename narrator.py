"""
narrator.py — Plain-language explanations of each pipeline step.

Each pipeline step hands the narrator a small summary dict of what it found.
The narrator asks Claude to explain that in plain language. If no LLM
credentials are configured, it falls back to a deterministic template so the
pipeline still runs and still says something useful.

The model never sees raw matrices — only compact summaries — which keeps
token use low and the explanations grounded.
"""

from __future__ import annotations

import json

from config import Config
from src.llm_client import LLMClient

# System prompt is versioned and kept out of the call site (global CLAUDE.md
# rule). Bump to _V2 rather than editing in place when the behavior changes.
NARRATOR_SYSTEM_PROMPT_V1 = """You are a bioinformatics teaching assistant embedded in a gene-expression
analysis pipeline. After each step, you receive a JSON summary of what that
step computed.

Explain, in 3-5 sentences of plain language:
- What this step did and why it matters in the analysis.
- What the numbers in the summary actually mean.
- One caveat or thing to watch for, when relevant.

Audience: a data scientist who knows stats and ML but is new to genomics. Use
analogies where they help. Do not invent numbers beyond the summary. No
markdown headers, just clear prose."""


# Human-readable labels for each pipeline step.
STEP_LABELS = {
    "fetch": "Data fetch",
    "preprocess": "Preprocessing & normalization",
    "differential": "Differential expression analysis",
    "cluster": "Sample clustering",
    "visualize": "Visualization",
}


class Narrator:
    """Generates step explanations via the configured LLM provider."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._client = LLMClient(config) if config.narration_available else None

    def narrate(self, step: str, summary: dict) -> str:
        """Return a plain-language explanation of one pipeline step."""
        if self._client is None:
            return self._fallback(step, summary)

        label = STEP_LABELS.get(step, step)
        user_msg = (
            f"Pipeline step: {label}\n\n"
            f"Summary JSON:\n{json.dumps(summary, indent=2, default=str)}"
        )
        try:
            resp = self._client.complete(
                system=NARRATOR_SYSTEM_PROMPT_V1,
                messages=[{"role": "user", "content": user_msg}],
                max_tokens=500,
            )
            return resp.content.strip()
        except Exception as exc:  # narration must never crash the pipeline
            return f"[narration unavailable: {exc}]\n{self._fallback(step, summary)}"

    def _fallback(self, step: str, summary: dict) -> str:
        """Deterministic explanation used when no LLM is available."""
        label = STEP_LABELS.get(step, step)
        lines = [f"{label} complete. Key results:"]
        for key, value in summary.items():
            if isinstance(value, (list, dict)):
                continue  # keep the fallback compact
            lines.append(f"  - {key.replace('_', ' ')}: {value}")
        lines.append("(Set ANTHROPIC_API_KEY for a narrated explanation.)")
        return "\n".join(lines)
