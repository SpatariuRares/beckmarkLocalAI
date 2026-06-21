from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ai_model_bench.models import BenchmarkResult


def write_results(
    results: list[BenchmarkResult],
    output_dir: str | Path,
    run_name: str | None = None,
) -> dict[str, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = run_name or datetime.now(timezone.utc).strftime("benchmark_%Y%m%d_%H%M%S")

    json_path = directory / f"{stem}.json"
    csv_path = directory / f"{stem}.csv"
    markdown_path = directory / f"{stem}.md"

    rows = [asdict(result) for result in results]
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(csv_path, rows)
    _write_markdown(markdown_path, results)

    return {"json": json_path, "csv": csv_path, "markdown": markdown_path}


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "model_name",
        "provider",
        "prompt_id",
        "prompt_category",
        "success",
        "latency_seconds",
        "quality_score",
        "estimated_cost",
        "currency",
        "input_tokens",
        "output_tokens",
        "output_length",
        "error",
        "response_text",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def _write_markdown(path: Path, results: list[BenchmarkResult]) -> None:
    lines = [
        "# Benchmark Results",
        "",
        "| Model | Prompt | Success | Latency s | Quality | Cost | Output chars | Error |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in results:
        error = (result.error or "").replace("|", "\\|")
        lines.append(
            "| "
            f"{result.model_name} | "
            f"{result.prompt_id} | "
            f"{result.success} | "
            f"{result.latency_seconds:.4f} | "
            f"{result.quality_score:.3f} | "
            f"{result.estimated_cost:.8f} {result.currency} | "
            f"{result.output_length} | "
            f"{error} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
