from __future__ import annotations

import time
from collections.abc import Callable, Iterable

from ai_model_bench.evaluation import estimate_cost, estimate_tokens, quality_score
from ai_model_bench.models import BenchmarkResult, ModelConfig, PromptCase
from ai_model_bench.providers.base import ModelProvider
from ai_model_bench.providers.factory import create_provider

ProviderFactory = Callable[[str], ModelProvider]


class BenchmarkRunner:
    def __init__(self, provider_factory: ProviderFactory = create_provider) -> None:
        self._provider_factory = provider_factory

    def run(
        self,
        models: Iterable[ModelConfig],
        prompts: Iterable[PromptCase],
    ) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        prompt_list = list(prompts)

        for model in models:
            try:
                provider = self._provider_factory(model.provider)
            except Exception as exc:  # Benchmark runs should continue across bad model config.
                results.extend(
                    self._failed_result(model, prompt, 0.0, exc) for prompt in prompt_list
                )
                continue
            for prompt in prompt_list:
                results.append(self._run_one(model, provider, prompt))

        return results

    def _run_one(
        self,
        model: ModelConfig,
        provider: ModelProvider,
        prompt: PromptCase,
    ) -> BenchmarkResult:
        started = time.perf_counter()
        try:
            response = provider.generate(model, prompt)
            latency = time.perf_counter() - started
            input_tokens = response.input_tokens or estimate_tokens(prompt.prompt)
            output_tokens = response.output_tokens or estimate_tokens(response.text)
            return BenchmarkResult(
                model_name=model.name,
                provider=model.provider,
                prompt_id=prompt.id,
                prompt_category=prompt.category,
                success=True,
                response_text=response.text,
                latency_seconds=round(latency, 4),
                output_length=len(response.text),
                quality_score=quality_score(prompt, response.text),
                estimated_cost=estimate_cost(
                    input_tokens,
                    output_tokens,
                    model.cost.input_per_1k,
                    model.cost.output_per_1k,
                ),
                currency=model.cost.currency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - benchmark results should capture provider failures.
            latency = time.perf_counter() - started
            return self._failed_result(model, prompt, latency, exc)

    def _failed_result(
        self,
        model: ModelConfig,
        prompt: PromptCase,
        latency: float,
        exc: Exception,
    ) -> BenchmarkResult:
        return BenchmarkResult(
            model_name=model.name,
            provider=model.provider,
            prompt_id=prompt.id,
            prompt_category=prompt.category,
            success=False,
            response_text="",
            latency_seconds=round(latency, 4),
            output_length=0,
            quality_score=0.0,
            estimated_cost=0.0,
            currency=model.cost.currency,
            input_tokens=estimate_tokens(prompt.prompt),
            output_tokens=0,
            error=f"{exc.__class__.__name__}: {exc}",
        )
