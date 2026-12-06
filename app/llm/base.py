"""Shared interface and API-key validation for LLM providers."""

from abc import ABC, abstractmethod


class LLMProviderError(RuntimeError):
    """A safe, provider-independent model request error."""


class LLMProvider(ABC):
    """Common text-generation interface for supported model providers."""

    @abstractmethod
    def generate_answer(self, prompt: str) -> str:
        """Generate a text response from a prompt."""


def require_api_key(api_key: str, variable_name: str) -> str:
    key = api_key.strip()
    if not key or key.startswith("your_"):
        raise ValueError(
            f"{variable_name} is missing or still a placeholder. "
            "Set it in the project .env file."
        )
    return key