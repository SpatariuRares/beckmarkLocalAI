from pathlib import Path

import pytest

from ai_model_bench.config import load_models, load_prompt_set
from ai_model_bench.errors import ConfigError


def test_load_models_from_yaml(tmp_path: Path) -> None:
    config = tmp_path / "models.yaml"
    config.write_text(
        """
models:
  - name: mock
    provider: mock
    model: deterministic
    model_type: chat
""",
        encoding="utf-8",
    )

    models = load_models(config)

    assert models[0].name == "mock"
    assert models[0].provider == "mock"


def test_load_models_rejects_missing_models_list(tmp_path: Path) -> None:
    config = tmp_path / "models.yaml"
    config.write_text("not_models: []\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        load_models(config)


def test_load_prompt_set(tmp_path: Path) -> None:
    prompts = tmp_path / "basic.yaml"
    prompts.write_text(
        """
prompts:
  - id: hello
    prompt: Say hello
    expected_keywords:
      - hello
""",
        encoding="utf-8",
    )

    loaded = load_prompt_set(prompts)

    assert loaded[0].id == "hello"
    assert loaded[0].expected_keywords == ("hello",)
