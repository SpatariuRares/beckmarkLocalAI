from ai_model_bench.benchmark import BenchmarkRunner
from ai_model_bench.models import ModelConfig, PromptCase


def test_benchmark_runs_prompt_with_mock_provider() -> None:
    runner = BenchmarkRunner()

    results = runner.run(
        [ModelConfig(name="mock", provider="mock", model="deterministic", model_type="chat")],
        [PromptCase(id="p1", prompt="Say hello", expected_keywords=("mock",))],
    )

    assert len(results) == 1
    assert results[0].success is True
    assert results[0].output_length > 0
    assert results[0].quality_score > 0


def test_benchmark_captures_provider_errors() -> None:
    runner = BenchmarkRunner()

    results = runner.run(
        [ModelConfig(name="bad", provider="unknown", model="x", model_type="chat")],
        [PromptCase(id="p1", prompt="Say hello")],
    )

    assert results[0].success is False
    assert "Unsupported provider" in str(results[0].error)
