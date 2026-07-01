# Architecture

The repository separates five concerns:

1. Model configuration in `configs/models/`, one JSON file per model.
2. Prompt sets in `prompts/*.yaml`.
3. Provider adapters in `ai_model_bench/providers/`.
4. Benchmark orchestration in `ai_model_bench/benchmark.py`.
5. Result persistence in `ai_model_bench/results.py`.

Provider adapters implement the `ModelProvider` interface and return a normalized
`ProviderResponse`. The runner converts those responses into `BenchmarkResult` rows with
latency, quality, token, cost, length, and error fields.

The default runtime deliberately avoids provider SDKs. OpenAI-compatible, Ollama, LM Studio,
and Hugging Face calls use HTTP through Python's standard library. If a provider needs a
special API shape, add a new adapter under `ai_model_bench/providers/` and register it in
`ai_model_bench/providers/factory.py`.

See `docs/future-structure-notes.md` for the intended future use of the currently lightweight
`models/` and `evaluations/` directories.
