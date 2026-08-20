"""Minimal DeepSeek client.

Shared by the glossary stage (G) and translation (S5). Deliberately small: one
JSON-mode chat call with retries, and nothing else.

Rate limiting is by *concurrency*, not requests per minute -- 2,500 simultaneous
connections on v4-flash, 500 on v4-pro, HTTP 429 above that. Callers control
their own fan-out; this class only handles one call at a time.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

import requests

__all__ = ["DeepSeek", "DeepSeekError", "Usage"]

BASE_URL = "https://api.deepseek.com"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class DeepSeekError(RuntimeError):
    pass


@dataclass
class Usage:
    """Token counters, accumulated across a run so cost is measured not guessed."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    def add(self, raw: dict[str, Any]) -> None:
        self.calls += 1
        self.prompt_tokens += raw.get("prompt_tokens", 0)
        self.completion_tokens += raw.get("completion_tokens", 0)
        self.cached_tokens += raw.get("prompt_cache_hit_tokens", 0)

    def __str__(self) -> str:
        hit = (self.cached_tokens / self.prompt_tokens * 100) if self.prompt_tokens else 0.0
        return (
            f"{self.calls} calls, {self.prompt_tokens:,} in "
            f"({hit:.0f}% cached), {self.completion_tokens:,} out"
        )


@dataclass
class DeepSeek:
    """
    `thinking` controls the reasoning budget:

      "disabled"  no chain of thought. Output tokens collapse to the answer
                  itself, and `temperature` starts working again -- thinking
                  mode silently ignores it.
      "low"/"high"/"max"   reasoning enabled at that effort ("high" is the API
                  default if the parameter is omitted entirely).

    This is not a tuning knob, it is the dominant cost and latency term. With
    reasoning on, translating one talk into one language cost 2.09M output
    tokens -- roughly 1,335 per sentence, against about 26 tokens of actual
    translation.
    """

    model: str = "deepseek-v4-flash"
    api_key: str = field(default_factory=lambda: os.environ.get("TRANSLATE_API_KEY", ""))
    timeout: float = 180.0
    max_retries: int = 4
    thinking: str | None = None
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise DeepSeekError(
                "TRANSLATE_API_KEY is not set. Run config.load_env() or "
                "`set -a; source .env; set +a` first."
            )
        self._session = requests.Session()

    def json_chat(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 32768,
    ) -> dict[str, Any]:
        """One JSON-mode completion. Returns the parsed object.

        The system message is sent first and byte-stable across a run so it
        lands in DeepSeek's prefix cache, where input is ~50x cheaper.

        `max_tokens` is generous because the v4 models reason before answering
        and **reasoning tokens count against this budget**. Set it too low and
        the model spends the whole allowance thinking, returning an empty
        string with finish_reason "length" -- which looks like a JSON parse
        failure unless you check for it, so we check for it.
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.thinking == "disabled":
            payload["thinking"] = {"type": "disabled"}
        elif self.thinking:
            payload["thinking"] = {"type": "enabled"}
            payload["reasoning_effort"] = self.thinking
        raw = self._post("/chat/completions", payload)
        self.usage.add(raw.get("usage") or {})
        choice = raw["choices"][0]
        content = choice["message"].get("content") or ""
        usage = raw.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)

        if choice.get("finish_reason") == "length" or not content.strip():
            raise DeepSeekError(
                f"model produced no answer: finish_reason="
                f"{choice.get('finish_reason')!r}, {reasoning:,} of "
                f"{usage.get('completion_tokens', 0):,} completion tokens went to "
                f"reasoning against a max_tokens of {max_tokens:,}. "
                f"Raise max_tokens or ask for less in one call."
            )
        return _decode_json(content)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.post(
                    BASE_URL + path,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last = exc  # network-level: always worth another go
            else:
                if response.status_code < 400:
                    return response.json()
                detail = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in RETRY_STATUS:
                    # 400 bad request, 401 bad key, 402 empty balance. Retrying
                    # cannot help and hides which one it was.
                    raise DeepSeekError(detail)
                last = DeepSeekError(detail)

            if attempt < self.max_retries:
                time.sleep(min(2**attempt + random.random(), 30.0))

        raise DeepSeekError(f"giving up after {self.max_retries + 1} attempts: {last}")


def _decode_json(content: str) -> Any:
    """Parse the model's answer, tolerating trailing prose.

    The model reliably emits a complete JSON object and then sometimes keeps
    talking -- a closing remark, a stray fence. `json.loads` rejects the whole
    response for that, which costs an entire batch: fifteen sentences get
    re-requested one at a time, and a sentence that fails the same way twice is
    dropped from the track altogether. `raw_decode` reads the first complete
    value and reports where it stopped, so the trailing text is ignored rather
    than fatal. Truncated output still raises -- a half-written object has no
    complete value to find, which is the case we do want to fail on.
    """
    text = content.strip()
    if text.startswith("```"):
        # ```json ... ``` -- drop the fence line and anything after the close.
        text = text.split("\n", 1)[-1] if "\n" in text else text
        fence = text.rfind("```")
        if fence != -1:
            text = text[:fence]
        text = text.strip()
    try:
        value, _end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as exc:
        raise DeepSeekError(
            f"model returned unparseable JSON: {exc}\n{content[:500]}"
        ) from exc
    return value
