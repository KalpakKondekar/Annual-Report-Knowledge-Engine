"""OpenAI provider using the official OpenAI Python SDK."""

from openai import APIError, OpenAI

from app.llm.base import LLMProvider, LLMProviderError, require_api_key


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self.client = OpenAI(
            api_key=require_api_key(api_key, "OPENAI_API_KEY")
        )
        self.model = model

    def generate_answer(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
        except APIError as error:
            raise LLMProviderError("OpenAI request failed.") from error
        answer = response.choices[0].message.content
        if not answer:
            raise LLMProviderError("OpenAI returned an empty response.")
        return answer