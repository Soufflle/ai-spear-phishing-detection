"""Minimal LLM API clients (standard library only).

- GeminiProvider: Google AI Studio REST API (generateContent).
- OpenAICompatibleProvider: any /chat/completions endpoint (OpenAI, Groq, OpenRouter, Ollama).

API keys are read from environment variables and never logged or written to disk.
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    """A failure of one request. fatal=True means the configuration is wrong; stop the run."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class Provider(Protocol):
    def complete(self, system: str, user: str, temperature: float) -> str: ...


class _HttpProvider:
    def __init__(self, rpm: float, max_retries: int = 6, timeout: float = 120.0, sleep=time.sleep):
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self.max_retries = max_retries
        self.timeout = timeout
        self._last = 0.0
        self._sleep = sleep

    def _throttle(self):
        wait = self._last + self.min_interval - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last = time.monotonic()

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            self._throttle()
            request = urllib.request.Request(url, data=data, method="POST",
                                             headers={"Content-Type": "application/json", **headers})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in RETRYABLE and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt * 2, 120)
                    self._sleep(delay)
                    continue
                detail = exc.read().decode("utf-8", "replace")[:300]
                raise ProviderError(f"HTTP {exc.code}: {detail}", fatal=exc.code in {400, 401, 403, 404}) from None
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.max_retries:
                    self._sleep(min(2 ** attempt * 2, 120))
                    continue
                raise ProviderError(f"Network error: {exc}") from None
        raise ProviderError("Retries exhausted")


def _key(env_name: str | None) -> str | None:
    if not env_name:
        return None
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise ProviderError(f"Environment variable {env_name} is not set", fatal=True)
    return value


class GeminiProvider(_HttpProvider):
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, api_key_env: str, rpm: float, **kwargs):
        super().__init__(rpm, **kwargs)
        self.model, self.api_key = model, _key(api_key_env)

    def complete(self, system: str, user: str, temperature: float) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
        }
        result = self._post(self.URL.format(model=self.model), payload, {"x-goog-api-key": self.api_key})
        try:
            return "".join(part.get("text", "") for part in result["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError):
            reason = (result.get("promptFeedback") or {}).get("blockReason") or "no candidates"
            raise ProviderError(f"Empty response ({reason})") from None


class OpenAICompatibleProvider(_HttpProvider):
    def __init__(self, model: str, base_url: str, api_key_env: str | None, rpm: float,
                 json_mode: bool = True, send_temperature: bool = True, **kwargs):
        super().__init__(rpm, **kwargs)
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = _key(api_key_env)
        self.json_mode, self.send_temperature = json_mode, send_temperature

    def complete(self, system: str, user: str, temperature: float) -> str:
        payload = {"model": self.model,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.send_temperature:
            payload["temperature"] = temperature
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        result = self._post(f"{self.base_url}/chat/completions", payload, headers)
        try:
            return result["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ProviderError("Malformed chat completion response") from None


def make_provider(settings: dict) -> Provider:
    settings = dict(settings)
    kind = settings.pop("provider")
    if not settings.get("model"):
        raise ProviderError("Set 'model' for this generator in the config", fatal=True)
    if kind == "gemini":
        return GeminiProvider(**settings)
    if kind == "openai_compatible":
        return OpenAICompatibleProvider(**settings)
    raise ProviderError(f"Unknown provider '{kind}'", fatal=True)
