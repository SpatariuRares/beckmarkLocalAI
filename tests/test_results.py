import json
from pathlib import Path

from ai_model_bench.models import BenchmarkResult
from ai_model_bench.results import write_prompt_results, write_results


def test_write_results_creates_json_csv_and_markdown(tmp_path: Path) -> None:
    result = BenchmarkResult(
        model_name="mock",
        provider="mock",
        prompt_id="p1",
        prompt_category="general",
        success=True,
        response_text="hello",
        latency_seconds=0.01,
        output_length=5,
        quality_score=0.9,
        estimated_cost=0.0,
        currency="USD",
        input_tokens=2,
        output_tokens=2,
    )

    paths = write_results([result], tmp_path, "run")

    assert set(paths) == {"json", "csv", "markdown"}
    assert paths["csv"].exists()
    assert paths["markdown"].read_text(encoding="utf-8").startswith("# Benchmark Results")
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data[0]["model_name"] == "mock"


def test_write_prompt_results_creates_prompt_directories(tmp_path: Path) -> None:
    result = BenchmarkResult(
        model_name="mock",
        provider="mock",
        prompt_id="p1",
        prompt_category="general",
        success=True,
        response_text="hello",
        latency_seconds=0.01,
        output_length=5,
        quality_score=0.9,
        estimated_cost=0.0,
        currency="USD",
        input_tokens=2,
        output_tokens=2,
    )

    paths = write_prompt_results([result], tmp_path)

    assert paths == {"p1": tmp_path / "p1"}
    assert (tmp_path / "p1" / "result.json").exists()
    assert (tmp_path / "p1" / "response.md").read_text(encoding="utf-8").startswith("# p1")
