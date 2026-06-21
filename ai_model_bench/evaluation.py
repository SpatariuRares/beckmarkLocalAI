from __future__ import annotations

from ai_model_bench.models import PromptCase


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text.split()) * 1.3))


def quality_score(prompt: PromptCase, response_text: str) -> float:
    text = response_text.strip()
    if not text:
        return 0.0

    score = 0.5
    length = len(text)
    if 80 <= length <= 4000:
        score += 0.25
    elif length > 0:
        score += 0.1

    if prompt.expected_keywords:
        response_lower = text.lower()
        matches = sum(
            1 for keyword in prompt.expected_keywords if keyword.lower() in response_lower
        )
        score += 0.25 * (matches / len(prompt.expected_keywords))
    else:
        score += 0.15

    return round(min(score, 1.0), 3)


def estimate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    input_per_1k: float,
    output_per_1k: float,
) -> float:
    input_cost = ((input_tokens or 0) / 1000) * input_per_1k
    output_cost = ((output_tokens or 0) / 1000) * output_per_1k
    return round(input_cost + output_cost, 8)
