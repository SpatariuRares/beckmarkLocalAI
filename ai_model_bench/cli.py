from __future__ import annotations

import argparse
from pathlib import Path

from ai_model_bench.benchmark import BenchmarkRunner
from ai_model_bench.config import load_models, load_prompt_set
from ai_model_bench.registry import ModelRegistry
from ai_model_bench.results import write_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AI model benchmarks.")
    parser.add_argument("--models", required=True, help="Comma-separated model names or 'all'.")
    parser.add_argument("--prompt-set", default="basic", help="Prompt set name under prompts/ without .yaml.")
    parser.add_argument("--config", default="configs/models.yaml", help="Path to model configuration YAML.")
    parser.add_argument("--prompts-dir", default="prompts", help="Directory containing prompt set YAML files.")
    parser.add_argument("--results-dir", default="results", help="Directory where benchmark outputs are written.")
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
    paths = write_results(results, args.results_dir, args.run_name)

    print("Benchmark complete.")
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
