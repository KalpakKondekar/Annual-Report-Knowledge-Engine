"""Gemini provider using Google's official google-genai SDK."""

from google import genai
from google.genai.errors import APIError

from app.llm.base import LLMProvider, LLMProviderError, require_api_key


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str) -> None:
        self.client = genai.Client(
            api_key=require_api_key(api_key, "GEMINI_API_KEY")
        )
        self.model = model

    def generate_answer(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except APIError as error:
            raise LLMProviderError("Gemini request failed.") from error
        if not response.text:
            raise LLMProviderError("Gemini returned an empty response.")
        return response.text