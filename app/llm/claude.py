"""Anthropic Claude provider using the official Anthropic Python SDK."""

from anthropic import APIError, Anthropic

from app.llm.base import LLMProvider, LLMProviderError, require_api_key


class ClaudeProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self.client = Anthropic(
            api_key=require_api_key(api_key, "ANTHROPIC_API_KEY")
        )
        self.model = model

    def generate_answer(self, prompt: str) -> str:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
        except APIError as error:
            raise LLMProviderError("Anthropic request failed.") from error
        answer = "".join(
            block.text
            for block in response.content
            if block.type == "text"
        )
        if not answer:
            raise LLMProviderError("Anthropic returned an empty response.")
        return answer