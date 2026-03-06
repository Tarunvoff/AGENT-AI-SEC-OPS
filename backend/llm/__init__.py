"""
backend.llm – Ollama LLM integration layer for AISecOps
"""
from .ollama_client import (
    OllamaClient,
    OllamaMessage,
    OllamaChatResponse,
    OllamaModelInfo,
    OllamaConnectionError,
    OllamaAPIError,
    OllamaModelNotFoundError,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
)
from .llm_manager import LLMManager, LLMResponse, get_llm_manager

__all__ = [
    # client
    "OllamaClient",
    "OllamaMessage",
    "OllamaChatResponse",
    "OllamaModelInfo",
    "OllamaConnectionError",
    "OllamaAPIError",
    "OllamaModelNotFoundError",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    # manager
    "LLMManager",
    "LLMResponse",
    "get_llm_manager",
]
