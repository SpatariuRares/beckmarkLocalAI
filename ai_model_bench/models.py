from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CostConfig:
    input_per_1k: float = 0.0
    output_per_1k: float = 0.0
    currency: str = "USD"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    model: str
    model_type: str
    endpoint: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 60.0
    retry_count: int = 1
    parameters: dict[str, Any] = field(default_factory=dict)
    cost: CostConfig = field(default_factory=CostConfig)
    notes: str = ""


@dataclass(frozen=True)
class PromptCase:
    id: str
    prompt: str
    category: str = "general"
    expected_keywords: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkResult:
    model_name: str
    provider: str
    prompt_id: str
    prompt_category: str
    success: bool
    response_text: str
    latency_seconds: float
    output_length: int
    quality_score: float
    estimated_cost: float
    currency: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
