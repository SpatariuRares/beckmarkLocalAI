import json
from pathlib import Path

import pytest

from ai_model_bench.config import load_models, load_prompt_set
from ai_model_bench.errors import ConfigError


def test_load_models_from_directory_one_file_per_model(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "mock.json").write_text(
        json.dumps({"provider": "mock", "model": "deterministic", "model_type": "chat"}),
        encoding="utf-8",
    )
    (models_dir / "other.json").write_text(
        json.dumps({"provider": "ollama", "model": "llama3"}),
        encoding="utf-8",
    )

    models = load_models(models_dir)

    assert [model.name for model in models] == ["mock", "other"]
    assert models[0].provider == "mock"


def test_load_models_name_defaults_to_filename(tmp_path: Path) -> None:
    config = tmp_path / "my-model.json"
    config.write_text(
        json.dumps({"provider": "mock", "model": "deterministic"}),
        encoding="utf-8",
    )

    models = load_models(config)

    assert models[0].name == "my-model"


def test_load_models_explicit_name_wins_over_filename(tmp_path: Path) -> None:
    config = tmp_path / "file-name.json"
    config.write_text(
        json.dumps({"name": "real-name", "provider": "mock", "model": "deterministic"}),
        encoding="utf-8",
    )

    models = load_models(config)

    assert models[0].name == "real-name"


def test_load_models_rejects_empty_directory(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    with pytest.raises(ConfigError):
        load_models(models_dir)


def test_load_models_rejects_missing_required_field(tmp_path: Path) -> None:
    config = tmp_path / "broken.json"
    config.write_text(json.dumps({"provider": "mock"}), encoding="utf-8")

    with pytest.raises(ConfigError):
        load_models(config)


def test_load_models_rejects_invalid_json(tmp_path: Path) -> None:
    config = tmp_path / "broken.json"
    config.write_text("not json", encoding="utf-8")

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


def test_load_prompt_set_rejects_missing_prompts_list(tmp_path: Path) -> None:
    prompts = tmp_path / "basic.yaml"
    prompts.write_text("not_prompts: []\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        load_prompt_set(prompts)
