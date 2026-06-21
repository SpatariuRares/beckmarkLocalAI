# Evaluations

The current benchmark includes a deterministic heuristic quality score implemented in
`ai_model_bench/evaluation.py`.

Future evaluation modules can be added here as documented rubrics, golden-answer sets, or
LLM-as-judge prompts. Keep judge model configuration separate from benchmarked model
configuration to avoid mixing evaluation cost with model cost.
