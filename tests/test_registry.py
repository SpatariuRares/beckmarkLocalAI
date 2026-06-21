import pytest

from ai_model_bench.errors import ConfigError
from ai_model_bench.models import ModelConfig
from ai_model_bench.registry import ModelRegistry


def test_registry_selects_models_by_name() -> None:
    registry = ModelRegistry(
        [
            ModelConfig(name="a", provider="mock", model="a", model_type="chat"),
            ModelConfig(name="b", provider="mock", model="b", model_type="chat"),
        ]
    )

    selected = registry.select(["b"])

    assert [model.name for model in selected] == ["b"]


def test_registry_rejects_duplicate_names() -> None:
    with pytest.raises(ConfigError):
        ModelRegistry(
            [
                ModelConfig(name="a", provider="mock", model="a", model_type="chat"),
                ModelConfig(name="a", provider="mock", model="b", model_type="chat"),
            ]
        )
