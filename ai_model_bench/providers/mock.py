from __future__ import annotations

from ai_model_bench.evaluation import estimate_tokens
from ai_model_bench.models import ModelConfig, PromptCase, ProviderResponse
from ai_model_bench.providers.base import ModelProvider


class MockProvider(ModelProvider):
    def generate(self, model: ModelConfig, prompt: PromptCase) -> ProviderResponse:
        text = (
            f"[mock:{model.name}] Response for prompt '{prompt.id}'. "
            f"This deterministic answer is used for offline tests and benchmarks."
        )
        return ProviderResponse(
            text=text,
            input_tokens=estimate_tokens(prompt.prompt),
            output_tokens=estimate_tokens(text),
            raw={"provider": "mock"},
        )
