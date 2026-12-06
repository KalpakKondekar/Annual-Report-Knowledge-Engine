import os
import sys

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL")

    if not api_key:
        print("Error: GEMINI_API_KEY is missing from the .env file.", file=sys.stderr)
        return

    if not model:
        print("Error: GEMINI_MODEL is missing from the .env file.", file=sys.stderr)
        return

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = "Explain what a balance sheet is in two sentences."
        response = client.models.generate_content(model=model, contents=prompt)
        print(response.text)
    except ImportError:
        print(
            "Error: The google-genai SDK is not installed. "
            "Install it with 'pip install google-genai'.",
            file=sys.stderr,
        )
    except Exception as error:
        print(
            f"Gemini API error ({type(error).__name__}). "
            "The request could not be completed.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
