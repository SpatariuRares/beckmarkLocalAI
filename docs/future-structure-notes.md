# Future Structure Notes

`models/` and `evaluations/` are intentionally lightweight for now.

## `models/`

Runtime model configuration lives in `configs/models/` (one JSON file per model), not in `models/`.

Use `models/` later only for model-specific notes or assets that should not be mixed with
benchmark code or runtime configuration.

Possible future examples:

- `models/gemma-4-e4b-lmstudio/notes.md`
- `models/llama3/quantization-notes.md`
- `models/local-downloads.md`

If the repository stays focused only on running configured providers, this directory can remain
empty or be removed.

## `evaluations/`

The current quality metric is implemented in `ai_model_bench/evaluation.py`.

Use `evaluations/` later for evaluation material that should be versioned separately from the
runner implementation.

Possible future examples:

- `evaluations/rubrics/basic.md`
- `evaluations/golden_answers/basic.yaml`
- `evaluations/judges/llm_judge_prompt.md`

If benchmarks only need simple automatic metrics, this directory can remain empty or be removed.

## Current Practical Rule

- `configs/`: model definitions used by the benchmark.
- `prompts/`: prompt sets executed by the benchmark.
- `results/`: benchmark outputs, grouped by prompt set, model name, and run name.
- `models/`: optional future notes/assets about specific models.
- `evaluations/`: optional future rubrics, golden answers, or judge prompts.
