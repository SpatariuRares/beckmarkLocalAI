# Results

Each benchmark run writes summary files under `results/<prompt-set>/<model-name>/<run-name>/`:

- `summary.json`: full machine-readable rows, including response text.
- `summary.csv`: spreadsheet-friendly rows.
- `summary.md`: compact summary table for human review.

The same run directory also contains one subdirectory per prompt:

- `result.json`: machine-readable result for that prompt.
- `response.md`: human-readable prompt result with metadata, error, and response text.

Important columns:

- `success`: whether the provider returned a usable response.
- `latency_seconds`: wall-clock request duration.
- `quality_score`: local heuristic score from 0 to 1.
- `estimated_cost`: token estimate multiplied by model pricing from config.
- `error`: normalized exception text for timeouts, bad config, and provider failures.

Cost estimates are only as accurate as the token counts and pricing configured for each model.
