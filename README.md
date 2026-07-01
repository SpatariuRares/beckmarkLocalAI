# AI Model Bench

AI Model Bench is a Python repository for registering, running, and comparing local and remote
AI models through a common benchmark workflow.

It supports:

- local models exposed by Ollama or LM Studio
- OpenAI-compatible remote APIs
- Hugging Face Inference API models
- deterministic mock models for offline tests and CI
- JSON, CSV, and Markdown benchmark outputs

## Repository Structure

```text
ai_model_bench/          Python package: config, registry, providers, runner, result writers
ai_model_bench/providers Provider adapters isolated from benchmark orchestration
configs/models/          Model registry, one JSON file per model
prompts/                 YAML prompt sets
models/                  Notes/assets for local model management
tests/                   Unit and functional tests
evaluations/             Evaluation rubrics and future judge assets
results/                 Generated benchmark outputs, grouped by prompt set, model, and run
scripts/                 Thin executable scripts
docs/                    Architecture and result interpretation notes
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure

Copy the environment example and fill only the providers you use:

```bash
cp .env.example .env
```

The CLI reads `.env` automatically when it is present in the current working directory. Values
already exported in your shell take precedence over `.env`. API keys must not be committed.

Models are configured in `configs/models/`, one JSON file per model. The file name (without
`.json`) is the model name used by the CLI, e.g. `configs/models/gpt-4o.json` defines the
`gpt-4o` model. Each file includes:

- `provider`: adapter name, such as `mock`, `ollama`, `openai-compatible`, `lm-studio`, or `huggingface-inference`
- `model`: provider model identifier
- `endpoint`: URL or environment variable reference like `$OPENAI_BASE_URL`
- `api_key_env`: environment variable name containing the API key
- `parameters`: provider-specific generation options
- `cost`: optional pricing used for estimated cost
- `notes`: operational notes

## Add A Model

Create `configs/models/my-local-model.json`:

```json
{
  "provider": "ollama",
  "model": "llama3",
  "model_type": "chat",
  "endpoint": "$OLLAMA_BASE_URL",
  "timeout_seconds": 120,
  "retry_count": 1,
  "parameters": {
    "temperature": 0.2
  }
}
```

For a provider with a different API shape, add an adapter implementing `ModelProvider` under
`ai_model_bench/providers/` and register it in `ai_model_bench/providers/factory.py`.

## Run Benchmarks

Run the offline mock model:

```bash
python run_benchmark.py --models mock-local --prompt-set basic
```

Run multiple models:

```bash
python run_benchmark.py --models llama3,gpt-4o --prompt-set basic
```

Run every configured model:

```bash
python run_benchmark.py --models all --prompt-set basic
```

Outputs are written under `results/<prompt-set>/<model-name>/<run-name>/`. Each run includes
`summary.json`, `summary.csv`, `summary.md`, and one directory per prompt containing
`result.json` and `response.md`.
For example, Gemma via LM Studio with the developer prompt set writes to
`results/developer/gemma-4-e4b-lmstudio/<run-name>/`.

## Run Tests

```bash
pytest
```

The test suite is offline by default and uses the mock provider, so it does not require API keys
or local model servers.

## Interpret Results

The benchmark records:

- response quality from a deterministic heuristic score between 0 and 1
- response latency in seconds
- estimated cost when token pricing is configured
- output length in characters
- token estimates or provider usage tokens when available
- provider errors and timeouts as failed result rows

See `docs/results.md` for column details and caveats.
