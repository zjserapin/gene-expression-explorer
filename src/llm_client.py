"""
llm_client.py — Provider-agnostic LLM client.

Swap provider in config.py only. The logic here, and every caller, stays
identical whether we talk to the Anthropic API (PoC) or AWS Bedrock (Ally).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import Config


@dataclass
class LLMResponse:
    """Normalized response shape across providers."""

    content: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


class LLMClient:
    """Wraps Anthropic API or AWS Bedrock behind one interface."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._client = self._init_client()

    def _init_client(self) -> Any:
        if self.config.llm_provider == "anthropic":
            import anthropic

            return anthropic.Anthropic(api_key=self.config.anthropic_api_key)
        if self.config.llm_provider == "bedrock":
            import boto3

            return boto3.client("bedrock-runtime", region_name=self.config.aws_region)
        raise ValueError(f"Unsupported LLM_PROVIDER: {self.config.llm_provider}")

    def complete(
        self,
        messages: list[dict],
        system: str = "",
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> LLMResponse:
        """Single-turn completion, returned as a normalized LLMResponse."""
        if self.config.llm_provider == "anthropic":
            return self._complete_anthropic(messages, system, max_tokens, **kwargs)
        if self.config.llm_provider == "bedrock":
            return self._complete_bedrock(messages, system, max_tokens, **kwargs)
        raise ValueError(f"Unsupported LLM_PROVIDER: {self.config.llm_provider}")

    def _complete_anthropic(
        self, messages: list[dict], system: str, max_tokens: int, **kwargs: Any
    ) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.config.llm_model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            **kwargs,
        )
        return LLMResponse(
            content=resp.content[0].text,
            model=resp.model,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason=resp.stop_reason,
        )

    def _complete_bedrock(
        self, messages: list[dict], system: str, max_tokens: int, **kwargs: Any
    ) -> LLMResponse:
        import json

        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "system": system,
                "messages": messages,
            }
        )
        resp = self._client.invoke_model(
            modelId=self.config.bedrock_model_id, body=body
        )
        result = json.loads(resp["body"].read())
        return LLMResponse(
            content=result["content"][0]["text"],
            model=result["model"],
            input_tokens=result["usage"]["input_tokens"],
            output_tokens=result["usage"]["output_tokens"],
            stop_reason=result["stop_reason"],
        )
