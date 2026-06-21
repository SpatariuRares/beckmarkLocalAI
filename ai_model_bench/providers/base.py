from __future__ import annotations

from abc import ABC, abstractmethod

from ai_model_bench.models import ModelConfig, PromptCase, ProviderResponse


class ModelProvider(ABC):
    @abstractmethod
    def generate(self, model: ModelConfig, prompt: PromptCase) -> ProviderResponse:
        """Execute a prompt against a configured model."""
