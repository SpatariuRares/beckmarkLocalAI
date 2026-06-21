from __future__ import annotations

from collections.abc import Iterable

from ai_model_bench.errors import ConfigError
from ai_model_bench.models import ModelConfig


class ModelRegistry:
    def __init__(self, models: Iterable[ModelConfig]) -> None:
        model_list = list(models)
        self._models = {model.name: model for model in model_list}
        if len(self._models) != len(model_list):
            raise ConfigError("Model names must be unique")

    def get(self, name: str) -> ModelConfig:
        try:
            return self._models[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._models)) or "none"
            raise ConfigError(f"Unknown model '{name}'. Available models: {available}") from exc

    def select(self, names: Iterable[str] | None = None) -> list[ModelConfig]:
        if names is None:
            return list(self._models.values())
        return [self.get(name.strip()) for name in names if name.strip()]

    def names(self) -> list[str]:
        return sorted(self._models)
