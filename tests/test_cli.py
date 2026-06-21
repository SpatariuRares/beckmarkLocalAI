from ai_model_bench.cli import grouped_results_by_model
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
