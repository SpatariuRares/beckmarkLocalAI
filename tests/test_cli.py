import json
import os
from pathlib import Path

from ai_model_bench.cli import grouped_results_by_model, load_env_file, main
from ai_model_bench.models import BenchmarkResult


def test_grouped_results_by_model() -> None:
    results = [
        _result("model-a", "p1"),
        _result("model-b", "p1"),
        _result("model-a", "p2"),
    ]

    grouped = grouped_results_by_model(results)

    assert sorted(grouped) == ["model-a", "model-b"]
    assert [result.prompt_id for result in grouped["model-a"]] == ["p1", "p2"]
    assert [result.prompt_id for result in grouped["model-b"]] == ["p1"]


def test_load_env_file_sets_missing_values(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        """
# Local server
LM_STUDIO_BASE_URL=http://localhost:1234/v1/chat/completions
QUOTED_VALUE="hello world"
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("LM_STUDIO_BASE_URL", raising=False)
    monkeypatch.delenv("QUOTED_VALUE", raising=False)

    load_env_file(env_file)

    assert os.environ["LM_STUDIO_BASE_URL"] == "http://localhost:1234/v1/chat/completions"
    assert os.environ["QUOTED_VALUE"] == "hello world"


def test_load_env_file_does_not_override_exported_values(
    tmp_path: Path, monkeypatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LM_STUDIO_BASE_URL=http://file-value\n", encoding="utf-8")
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://exported-value")

    load_env_file(env_file)

    assert os.environ["LM_STUDIO_BASE_URL"] == "http://exported-value"


def test_main_writes_results_under_prompt_model_and_run(
    tmp_path: Path, monkeypatch
) -> None:
    config_dir = tmp_path / "models"
    config_dir.mkdir()
    (config_dir / "mock-local.json").write_text(
        json.dumps({"provider": "mock", "model": "deterministic", "model_type": "chat"}),
        encoding="utf-8",
    )
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "developer.yaml").write_text(
        """
prompts:
  - id: p1
    prompt: Say hello
    expected_keywords:
      - mock
""",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    monkeypatch.chdir(tmp_path)

    exit_code = main(
        [
            "--models",
            "mock-local",
            "--prompt-set",
            "developer",
            "--config",
            str(config_dir),
            "--prompts-dir",
            str(prompts_dir),
            "--results-dir",
            str(results_dir),
            "--run-name",
            "run-1",
        ]
    )

    output_dir = results_dir / "developer" / "mock-local" / "run-1"
    assert exit_code == 0
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "summary.csv").exists()
    assert (output_dir / "summary.md").exists()
    assert (output_dir / "p1" / "result.json").exists()
    assert (output_dir / "p1" / "response.md").exists()


def _result(model_name: str, prompt_id: str) -> BenchmarkResult:
    return BenchmarkResult(
        model_name=model_name,
        provider="mock",
        prompt_id=prompt_id,
        prompt_category="general",
        success=True,
        response_text="ok",
        latency_seconds=0.01,
        output_length=2,
        quality_score=1.0,
        estimated_cost=0.0,
        currency="USD",
    )
