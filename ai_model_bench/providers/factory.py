from __future__ import annotations

from ai_model_bench.errors import ConfigError
from ai_model_bench.providers.base import ModelProvider
from ai_model_bench.providers.http_json import (
    HuggingFaceInferenceProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from ai_model_bench.providers.mock import MockProvider


def create_provider(provider_name: str) -> ModelProvider:
    normalized = provider_name.lower().strip()
    if normalized == "mock":
        return MockProvider()
    if normalized in {"openai", "openai-compatible", "lm-studio"}:
        return OpenAICompatibleProvider()
    if normalized == "ollama":
        return OllamaProvider()
    if normalized in {"huggingface", "huggingface-inference"}:
        return HuggingFaceInferenceProvider()

    raise ConfigError(
        f"Unsupported provider '{provider_name}'. "
        "Add an adapter in ai_model_bench/providers or use mock, openai-compatible, ollama, huggingface-inference."
    )
