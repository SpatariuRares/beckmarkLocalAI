from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ai_model_bench.errors import ConfigError
from ai_model_bench.models import CostConfig, ModelConfig, PromptCase


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ConfigError(f"Expected a YAML object in {path}")
    return data


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as error:
            raise ConfigError(f"Invalid JSON in {path}: {error}") from error

    if not isinstance(data, dict):
        raise ConfigError(f"Expected a JSON object in {path}")
    return data


def load_models(path: str | Path) -> list[ModelConfig]:
    """Load model configurations from a directory of per-model JSON files.

    Each `<name>.json` file describes one model; the file stem is the model
    name unless the file sets an explicit "name" field. A path to a single
    JSON file loads just that model.
    """
    root = Path(path)
    if root.is_dir():
        files = sorted(root.glob("*.json"))
        if not files:
            raise ConfigError(f"No model JSON files found in {root}")
        return [_load_model_file(file) for file in files]
    return [_load_model_file(root)]


def _load_model_file(path: Path) -> ModelConfig:
    raw = load_json(path)
    raw.setdefault("name", path.stem)
    return _parse_model(raw, path)


def load_prompt_set(path: str | Path) -> list[PromptCase]:
    data = load_yaml(Path(path))
    raw_prompts = data.get("prompts")
    if not isinstance(raw_prompts, list):
        raise ConfigError("Prompt set must contain a 'prompts' list")

    prompts: list[PromptCase] = []
    for index, raw in enumerate(raw_prompts):
        if not isinstance(raw, dict):
            raise ConfigError(f"Prompt entry at index {index} must be an object")

        prompt_id = _required_string(raw, "id", f"prompt[{index}]")
        prompt = _required_string(raw, "prompt", f"prompt[{index}]")
        expected_keywords = raw.get("expected_keywords") or []
        if not isinstance(expected_keywords, list):
            raise ConfigError(f"prompt[{index}].expected_keywords must be a list")

        prompts.append(
            PromptCase(
                id=prompt_id,
                prompt=prompt,
                category=str(raw.get("category", "general")),
                expected_keywords=tuple(str(item) for item in expected_keywords),
                notes=str(raw.get("notes", "")),
            )
        )
    return prompts


def _parse_model(raw: dict[str, Any], path: Path) -> ModelConfig:
    context = str(path)
    cost_raw = raw.get("cost") or {}
    if not isinstance(cost_raw, dict):
        raise ConfigError(f"{context}: cost must be an object")

    parameters = raw.get("parameters") or {}
    if not isinstance(parameters, dict):
        raise ConfigError(f"{context}: parameters must be an object")

    return ModelConfig(
        name=_required_string(raw, "name", context),
        provider=_required_string(raw, "provider", context),
        model=_required_string(raw, "model", context),
        model_type=str(raw.get("model_type", "chat")),
        endpoint=_optional_string(raw, "endpoint"),
        api_key_env=_optional_string(raw, "api_key_env"),
        timeout_seconds=float(raw.get("timeout_seconds", 60)),
        retry_count=int(raw.get("retry_count", 1)),
        parameters=parameters,
        cost=CostConfig(
            input_per_1k=float(cost_raw.get("input_per_1k", 0.0)),
            output_per_1k=float(cost_raw.get("output_per_1k", 0.0)),
            currency=str(cost_raw.get("currency", "USD")),
        ),
        notes=str(raw.get("notes", "")),
    )


def _required_string(raw: dict[str, Any], key: str, context: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}: '{key}' must be a non-empty string")
    return value


def _optional_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{key} must be a string")
    return value
