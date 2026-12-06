"""Provider selection for the provider-agnostic LLM layer."""

from functools import lru_cache

from app.llm.base import LLMProvider
from app.llm.claude import ClaudeProvider
from app.llm.gemini import GeminiProvider
from app.llm.openai_provider import OpenAIProvider
from config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Construct and reuse the configured provider for this process."""
    if LLM_PROVIDER == "gemini":
        return GeminiProvider(GEMINI_API_KEY, GEMINI_MODEL)
    if LLM_PROVIDER == "openai":
        return OpenAIProvider(OPENAI_API_KEY, OPENAI_MODEL)
    if LLM_PROVIDER in {"anthropic", "claude"}:
        return ClaudeProvider(ANTHROPIC_API_KEY, ANTHROPIC_MODEL)

    raise ValueError(
        "Unsupported LLM_PROVIDER. Choose gemini, openai, or anthropic."
    )