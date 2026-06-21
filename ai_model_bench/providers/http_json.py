from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from typing import Any

from ai_model_bench.errors import ConfigError, ProviderError, ProviderTimeout
from ai_model_bench.evaluation import estimate_tokens
from ai_model_bench.models import ModelConfig, PromptCase, ProviderResponse
from ai_model_bench.providers.base import ModelProvider


class OpenAICompatibleProvider(ModelProvider):
    """Provider for OpenAI, LM Studio, and compatible chat-completions APIs."""

    def generate(self, model: ModelConfig, prompt: PromptCase) -> ProviderResponse:
        endpoint = _resolve_endpoint(model)
        body = {
            "model": model.model,
            "messages": [{"role": "user", "content": prompt.prompt}],
            **model.parameters,
        }
        data = _request_json(
            endpoint=endpoint,
            body=body,
            model=model,
            auth_header="Bearer",
        )

        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("OpenAI-compatible response did not contain choices[0].message.content") from exc

        usage = data.get("usage") if isinstance(data, dict) else None
        return ProviderResponse(
            text=str(text),
            input_tokens=_usage_value(usage, "prompt_tokens") or estimate_tokens(prompt.prompt),
            output_tokens=_usage_value(usage, "completion_tokens") or estimate_tokens(str(text)),
            raw=data,
        )


class OllamaProvider(ModelProvider):
    """Provider for Ollama's /api/chat endpoint."""

    def generate(self, model: ModelConfig, prompt: PromptCase) -> ProviderResponse:
        endpoint = _resolve_endpoint(model)
        body = {
            "model": model.model,
            "messages": [{"role": "user", "content": prompt.prompt}],
            "stream": False,
            "options": model.parameters,
        }
        data = _request_json(endpoint=endpoint, body=body, model=model, auth_header=None)

        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderError("Ollama response did not contain message.content") from exc

        return ProviderResponse(
            text=str(text),
            input_tokens=estimate_tokens(prompt.prompt),
            output_tokens=estimate_tokens(str(text)),
            raw=data,
        )


class HuggingFaceInferenceProvider(ModelProvider):
    """Provider for the Hugging Face Inference API text-generation shape."""

    def generate(self, model: ModelConfig, prompt: PromptCase) -> ProviderResponse:
        endpoint = model.endpoint or f"https://api-inference.huggingface.co/models/{model.model}"
        body = {"inputs": prompt.prompt, "parameters": model.parameters}
        data = _request_json(endpoint=endpoint, body=body, model=model, auth_header="Bearer")

        text = _extract_huggingface_text(data)
        return ProviderResponse(
            text=text,
            input_tokens=estimate_tokens(prompt.prompt),
            output_tokens=estimate_tokens(text),
            raw={"response": data},
        )


def _request_json(
    endpoint: str,
    body: dict[str, Any],
    model: ModelConfig,
    auth_header: str | None,
) -> dict[str, Any] | list[Any]:
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = _resolve_api_key(model)
    if api_key and auth_header:
        headers["Authorization"] = f"{auth_header} {api_key}"

    last_error: Exception | None = None
    attempts = max(1, model.retry_count + 1)
    for attempt in range(attempts):
        request = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=model.timeout_seconds) as response:
                response_body = response.read().decode("utf-8")
            return json.loads(response_body)
        except socket.timeout as exc:
            last_error = exc
            if attempt == attempts - 1:
                raise ProviderTimeout(f"Request to {model.name} timed out") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(f"Provider HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == attempts - 1:
                raise ProviderError(f"Provider request failed: {exc}") from exc

        time.sleep(min(2**attempt, 5))

    raise ProviderError(f"Provider request failed: {last_error}")


def _resolve_endpoint(model: ModelConfig) -> str:
    endpoint = model.endpoint
    if endpoint and endpoint.startswith("$"):
        endpoint = os.getenv(endpoint[1:])
    if not endpoint:
        raise ConfigError(f"Model '{model.name}' requires an endpoint")
    return endpoint


def _resolve_api_key(model: ModelConfig) -> str | None:
    if not model.api_key_env:
        return None
    value = os.getenv(model.api_key_env)
    if not value:
        raise ConfigError(f"Missing required environment variable: {model.api_key_env}")
    return value


def _usage_value(usage: object, key: str) -> int | None:
    if isinstance(usage, dict) and isinstance(usage.get(key), int):
        return usage[key]
    return None


def _extract_huggingface_text(data: dict[str, Any] | list[Any]) -> str:
    if isinstance(data, list) and data and isinstance(data[0], dict):
        generated = data[0].get("generated_text")
        if isinstance(generated, str):
            return generated
    if isinstance(data, dict):
        generated = data.get("generated_text")
        if isinstance(generated, str):
            return generated
        error = data.get("error")
        if isinstance(error, str):
            raise ProviderError(f"Hugging Face error: {error}")
    raise ProviderError("Hugging Face response did not contain generated_text")
