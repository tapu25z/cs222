"""Ollama API client with the same ``generate_chat`` interface as ``LLMRunner``.

Works with the hosted Ollama API (https://ollama.com) or a local server.
The API key is read from ``OLLAMA_API_KEY`` or from a key file; it is never
logged or written to result files.
"""

import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import requests


def read_api_key(key_file: Optional[str] = None) -> Optional[str]:
    """Return the API key from OLLAMA_API_KEY or a file.

    The file may contain the bare key or a ``label: key`` line.
    """
    key = os.environ.get("OLLAMA_API_KEY")
    if key:
        return key.strip()
    if key_file and os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if ":" in line:
                    line = line.split(":", 1)[1].strip()
                return line
    return None


class OllamaRunner:
    def __init__(
        self,
        model_id: str = "gpt-oss:20b",
        host: str = "https://ollama.com",
        api_key: Optional[str] = None,
        think: Any = "high",
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = 32768,
        request_timeout: int = 900,
        max_api_retries: int = 6,
    ):
        self.model_id = model_id
        self.host = host.rstrip("/")
        self.api_key = api_key
        self.think = think
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.request_timeout = request_timeout
        self.max_api_retries = max_api_retries
        self.session = requests.Session()

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def chat(self, messages: List[Dict[str, str]], max_new_tokens_override: Optional[int] = None) -> Dict[str, Any]:
        """Call /api/chat and return content, thinking and token counts."""
        options: Dict[str, Any] = {}
        if self.temperature is not None:
            options["temperature"] = self.temperature
        limit = max_new_tokens_override or self.max_new_tokens
        if limit:
            options["num_predict"] = int(limit)
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if self.think is not None:
            payload["think"] = self.think

        last_err = None
        attempt = -1
        while attempt < self.max_api_retries:
            attempt += 1
            try:
                resp = self.session.post(
                    f"{self.host}/api/chat", json=payload,
                    headers=self._headers(), timeout=self.request_timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    msg = data.get("message") or {}
                    return {
                        "content": msg.get("content") or "",
                        "thinking": msg.get("thinking") or "",
                        "eval_count": int(data.get("eval_count") or 0),
                        "prompt_eval_count": int(data.get("prompt_eval_count") or 0),
                        "done_reason": data.get("done_reason"),
                        "total_duration_s": (data.get("total_duration") or 0) / 1e9,
                    }
                body = resp.text[:300]
                last_err = f"HTTP {resp.status_code}: {body}"
                # 401/403/404 will not get better by retrying.
                if resp.status_code in (400, 401, 403, 404):
                    raise RuntimeError(last_err)
                if resp.status_code == 429 and "concurrent" in body:
                    # Concurrency cap: wait for a slot without using up the retry budget.
                    attempt -= 1
                    time.sleep(random.uniform(10, 30))
                    continue
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            wait = min(300, (2 ** attempt) * 5) + random.uniform(0, 3)
            print(f"[WARN] Ollama call failed ({last_err}); retry in {wait:.0f}s", flush=True)
            time.sleep(wait)
        raise RuntimeError(f"Ollama API failed after retries: {last_err}")

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens_override: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ) -> Tuple[str, int]:
        """Drop-in replacement for LLMRunner.generate_chat."""
        out = self.chat(messages, max_new_tokens_override)
        return out["content"].strip(), out["eval_count"]
