from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

from ai_model_bench.benchmark import BenchmarkRunner
from ai_model_bench.config import load_models, load_prompt_set
from ai_model_bench.models import BenchmarkResult
from ai_model_bench.registry import ModelRegistry
from ai_model_bench.results import write_prompt_results, write_results


def grouped_results_by_model(
    results: list[BenchmarkResult],
) -> dict[str, list[BenchmarkResult]]:
    grouped: dict[str, list[BenchmarkResult]] = {}
    for result in results:
        grouped.setdefault(result.model_name, []).append(result)
    return grouped


def load_env_file(path: Path = Path(".env")) -> None:
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip()
        if not key:
            continue

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def default_run_name() -> str:
    return datetime.now(timezone.utc).strftime("benchmark_%Y%m%d_%H%M%S")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AI model benchmarks.")
    parser.add_argument("--models", required=True, help="Comma-separated model names or 'all'.")
    parser.add_argument("--prompt-set", default="basic", help="Prompt set name under prompts/ without .yaml.")
    parser.add_argument(
        "--config",
        default="configs/models",
        help="Directory of per-model JSON files, or path to a single model JSON file.",
    )
    parser.add_argument("--prompts-dir", default="prompts", help="Directory containing prompt set YAML files.")
    parser.add_argument(
        "--results-dir",
        default="results",
        help=(
            "Root directory for benchmark outputs. Files are written under "
            "<results-dir>/<prompt-set>/<model-name>/<run-name>/."
        ),
    )
    parser.add_argument("--run-name", default=None, help="Optional output file stem.")
    args = parser.parse_args(argv)

    load_env_file()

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
    run_name = args.run_name or default_run_name()
    for model_name, model_results in grouped_results_by_model(results).items():
        output_dir = Path(args.results_dir) / args.prompt_set / model_name / run_name
        summary_paths = write_results(model_results, output_dir, "summary")
        prompt_paths = write_prompt_results(model_results, output_dir)
        grouped_paths[model_name] = {**summary_paths, "prompt_dirs": prompt_paths}

    print("Benchmark complete.")
    for model_name, paths in grouped_paths.items():
        print(f"model: {model_name}")
        for kind in ("json", "csv", "markdown"):
            print(f"{kind}: {paths[kind]}")
        print(f"prompt_dirs: {len(paths['prompt_dirs'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
