# Results

Each benchmark run writes three files under `results/<model-name>/`:

- JSON: full machine-readable rows, including response text.
- CSV: spreadsheet-friendly rows.
- Markdown: compact summary table for human review.

Important columns:

- `success`: whether the provider returned a usable response.
- `latency_seconds`: wall-clock request duration.
- `quality_score`: local heuristic score from 0 to 1.
- `estimated_cost`: token estimate multiplied by model pricing from config.
- `error`: normalized exception text for timeouts, bad config, and provider failures.

Cost estimates are only as accurate as the token counts and pricing configured for each model.
