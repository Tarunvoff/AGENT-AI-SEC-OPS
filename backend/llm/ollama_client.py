"""
Ollama Client for AISecOps
==========================
Async HTTP client for a locally-running Ollama instance.

Supports:
  - Chat completions  (messages list, system prompt)
  - Single-turn generation  (raw prompt)
  - Streaming responses  (async generator)
  - Model listing & health check
  - Per-request timeout & retry

Ollama REST API reference: https://github.com/ollama/ollama/blob/main/docs/api.md

Default base URL: http://localhost:11434  (override via OLLAMA_BASE_URL env var)
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import AsyncGenerator, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL: str    = os.getenv("OLLAMA_MODEL",    "tinyllama:latest")
DEFAULT_TIMEOUT: float = float(os.getenv("OLLAMA_TIMEOUT_S", "30"))

_CHAT_ENDPOINT       = "/api/chat"
_GENERATE_ENDPOINT   = "/api/generate"
_TAGS_ENDPOINT       = "/api/tags"
_SHOW_ENDPOINT       = "/api/show"
_PULL_ENDPOINT       = "/api/pull"
_VERSION_ENDPOINT    = "/api/version"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class OllamaMessage:
    role: str       # "system" | "user" | "assistant"
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class OllamaChatResponse:
    model: str
    content: str
    done: bool
    total_duration_ms: float
    eval_count: int
    prompt_eval_count: int
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "OllamaChatResponse":
        msg = data.get("message", {})
        return cls(
            model=data.get("model", ""),
            content=msg.get("content", ""),
            done=data.get("done", False),
            total_duration_ms=data.get("total_duration", 0) / 1_000_000,  # ns → ms
            eval_count=data.get("eval_count", 0),
            prompt_eval_count=data.get("prompt_eval_count", 0),
            raw=data,
        )

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "content": self.content,
            "done": self.done,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "eval_count": self.eval_count,
            "prompt_eval_count": self.prompt_eval_count,
        }


@dataclass
class OllamaModelInfo:
    name: str
    size_bytes: int
    modified_at: str
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "size_gb": round(self.size_bytes / 1e9, 2),
            "modified_at": self.modified_at,
            "family": self.family,
            "parameter_size": self.parameter_size,
            "quantization": self.quantization,
        }


# ---------------------------------------------------------------------------
# OllamaClient
# ---------------------------------------------------------------------------

class OllamaClient:
    """
    Async client for the Ollama REST API.

    Usage::

        async with OllamaClient() as client:
            response = await client.chat(
                messages=[OllamaMessage("user", "What is 2+2?")],
                model="llama3.2",
            )
            print(response.content)
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        default_model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "OllamaClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
        )
        return self

    async def __aexit__(self, *_) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        """Create a fresh HTTP client for this call.

        Intentionally does NOT cache the client across calls.  A cached
        httpx.AsyncClient is bound to the event loop that created it; reusing it
        from a different loop (e.g. a new asyncio.run() call) raises
        'Event loop is closed'.  Creating a new client per call is cheap
        compared to the actual HTTP round-trip.
        """
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
        )

    # ------------------------------------------------------------------
    # Core: Chat completion
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: List[OllamaMessage],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> OllamaChatResponse:
        """
        Single-turn or multi-turn chat completion.

        Args:
            messages:      Conversation history (OllamaMessage list).
            model:         Model name; falls back to default_model.
            system_prompt: Prepended as a system message if provided.
            temperature:   Sampling temperature (0 = deterministic).
            max_tokens:    Maximum tokens to generate.
            options:       Raw Ollama model options dict.

        Returns:
            OllamaChatResponse
        """
        model = model or self.default_model

        # Optionally prepend a system turn
        all_messages: List[Dict] = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(m.to_dict() for m in messages)

        opts: Dict = dict(options or {})
        opts["temperature"] = temperature
        if max_tokens:
            opts["num_predict"] = max_tokens

        payload = {
            "model": model,
            "messages": all_messages,
            "stream": False,
            "options": opts,
        }

        t0 = time.perf_counter()
        async with self._get_client() as client:
            try:
                resp = await client.post(_CHAT_ENDPOINT, json=payload)
                resp.raise_for_status()
                data = resp.json()
                elapsed = (time.perf_counter() - t0) * 1000
                logger.debug(
                    f"Ollama chat  model={model}  tokens={data.get('eval_count',0)}  "
                    f"latency={elapsed:.0f}ms"
                )
                return OllamaChatResponse.from_dict(data)
            except httpx.ConnectError:
                raise OllamaConnectionError(
                    f"Cannot reach Ollama at {self.base_url}. "
                    "Is Ollama running?  Start with: ollama serve"
                )
            except httpx.HTTPStatusError as exc:
                raise OllamaAPIError(f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}")

    # ------------------------------------------------------------------
    # Core: Simple generate (single prompt, no history)
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> OllamaChatResponse:
        """
        Non-streaming single-prompt generate call.
        Internally uses the /api/generate endpoint for speed.
        """
        model = model or self.default_model

        payload: Dict = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                **({"num_predict": max_tokens} if max_tokens else {}),
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        t0 = time.perf_counter()
        async with self._get_client() as client:
            try:
                resp = await client.post(_GENERATE_ENDPOINT, json=payload)
                resp.raise_for_status()
                data = resp.json()
                elapsed = (time.perf_counter() - t0) * 1000
                logger.debug(f"Ollama generate  model={model}  latency={elapsed:.0f}ms")

                # Normalise to OllamaChatResponse shape
                data["message"] = {"role": "assistant", "content": data.get("response", "")}
                return OllamaChatResponse.from_dict(data)
            except httpx.ConnectError:
                raise OllamaConnectionError(
                    f"Cannot reach Ollama at {self.base_url}. "
                    "Is Ollama running?  Start with: ollama serve"
                )
            except httpx.HTTPStatusError as exc:
                raise OllamaAPIError(f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}")

    # ------------------------------------------------------------------
    # Streaming chat
    # ------------------------------------------------------------------

    async def stream_chat(
        self,
        messages: List[OllamaMessage],
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
    ) -> AsyncGenerator[str, None]:
        """
        Streaming chat — yields text chunks as they arrive.

        Usage::
            async for chunk in client.stream_chat(messages):
                print(chunk, end="", flush=True)
        """
        model = model or self.default_model

        all_messages: List[Dict] = []
        if system_prompt:
            all_messages.append({"role": "system", "content": system_prompt})
        all_messages.extend(m.to_dict() for m in messages)

        payload = {
            "model": model,
            "messages": all_messages,
            "stream": True,
            "options": {"temperature": temperature},
        }

        async with self._get_client() as client:
            try:
                async with client.stream("POST", _CHAT_ENDPOINT, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                yield token
                            if chunk.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue
            except httpx.ConnectError:
                raise OllamaConnectionError(
                    f"Cannot reach Ollama at {self.base_url}. "
                    "Is Ollama running?  Start with: ollama serve"
                )

    # ------------------------------------------------------------------
    # Model management
    # ------------------------------------------------------------------

    async def list_models(self) -> List[OllamaModelInfo]:
        """Return all locally available models."""
        async with self._get_client() as client:
            try:
                resp = await client.get(_TAGS_ENDPOINT)
                resp.raise_for_status()
                data = resp.json()
                models: List[OllamaModelInfo] = []
                for m in data.get("models", []):
                    details = m.get("details", {})
                    models.append(OllamaModelInfo(
                        name=m.get("name", ""),
                        size_bytes=m.get("size", 0),
                        modified_at=m.get("modified_at", ""),
                        family=details.get("family", ""),
                        parameter_size=details.get("parameter_size", ""),
                        quantization=details.get("quantization_level", ""),
                    ))
                return models
            except httpx.ConnectError:
                raise OllamaConnectionError(
                    f"Cannot reach Ollama at {self.base_url}. "
                    "Is Ollama running?  Start with: ollama serve"
                )

    async def health_check(self) -> Dict:
        """
        Check Ollama connectivity and version.

        Returns:
            dict with keys: connected, version, base_url, default_model
        """
        async with self._get_client() as client:
            try:
                resp = await client.get(_VERSION_ENDPOINT, timeout=5.0)
                resp.raise_for_status()
                version_data = resp.json()

                models = await self.list_models()
                return {
                    "connected": True,
                    "version": version_data.get("version", "unknown"),
                    "base_url": self.base_url,
                    "default_model": self.default_model,
                    "available_models": [m.name for m in models],
                    "model_count": len(models),
                }
            except (httpx.ConnectError, httpx.TimeoutException):
                return {
                    "connected": False,
                    "version": None,
                    "base_url": self.base_url,
                    "default_model": self.default_model,
                    "error": f"Cannot connect to Ollama at {self.base_url}",
                }
            except Exception as exc:
                return {
                    "connected": False,
                    "version": None,
                    "base_url": self.base_url,
                    "default_model": self.default_model,
                    "error": str(exc),
                }

    async def is_model_available(self, model: str) -> bool:
        """Return True if ``model`` is pulled locally."""
        try:
            models = await self.list_models()
            return any(m.name == model or m.name.startswith(f"{model}:") for m in models)
        except OllamaConnectionError:
            return False

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class OllamaError(Exception):
    """Base class for Ollama client errors."""


class OllamaConnectionError(OllamaError):
    """Raised when Ollama server is unreachable."""


class OllamaAPIError(OllamaError):
    """Raised on non-2xx HTTP responses."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the requested model is not available locally."""
