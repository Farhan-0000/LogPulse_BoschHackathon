"""Local Ollama LLM client package for LogPulse's two-step multi-agent workflow."""

from backend.llm.ollama_client import (
    OllamaClient,
    OllamaStructuredOutputError,
    OllamaUnavailableError,
)

__all__ = [
    "OllamaClient",
    "OllamaStructuredOutputError",
    "OllamaUnavailableError",
]
