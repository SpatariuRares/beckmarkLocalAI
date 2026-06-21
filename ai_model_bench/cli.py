from __future__ import annotations

import argparse
from pathlib import Path

from ai_model_bench.benchmark import BenchmarkRunner
from ai_model_bench.config import load_models, load_prompt_set
from ai_model_bench.models import BenchmarkResult
from ai_model_bench.registry import ModelRegistry
from ai_model_bench.results import write_results


def grouped_results_by_model(
    results: list[BenchmarkResult],
) -> dict[str, list[BenchmarkResult]]:
    grouped: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        grouped.setdefault(result.model_name, []).append(result)
    return grouped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AI model benchmarks.")
    parser.add_argument("--models", required=True, help="Comma-separated model names or 'all'.")
    parser.add_argument("--prompt-set", default="basic", help="Prompt set name under prompts/ without .yaml.")
    parser.add_argument("--config", default="configs/models.yaml", help="Path to model configuration YAML.")
    parser.add_argument("--prompts-dir", default="prompts", help="Directory containing prompt set YAML files.")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Root directory for benchmark outputs. Files are written under <results-dir>/<model-name>/.",
    )
    parser.add_argument("--run-name", default=None, help="Optional output file stem.")
    args = parser.parse_args(argv)

    registry = ModelRegistry(load_models(args.config))
    selected_models = (
        registry.select(None)
        if args.models.lower() == "all"
        else registry.select(args.models.split(","))
    )
    prompts_path = Path(args.prompts_dir) / f"{args.prompt_set}.yaml"
    prompts = load_prompt_set(prompts_path)

    results = BenchmarkRunner().run(selected_models, prompts)
    grouped_paths = {}
    for model_name, model_results in grouped_results_by_model(results).items():
        output_dir = Path(args.results_dir) / model_name
        grouped_paths[model_name] = write_results(model_results, output_dir, args.run_name)

    print("Benchmark complete.")
    for model_name, paths in grouped_paths.items():
        print(f"model: {model_name}")
        for kind, path in paths.items():
            print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
