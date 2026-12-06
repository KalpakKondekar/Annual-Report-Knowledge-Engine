"""HTTP routes for the Annual Report Knowledge Engine."""

from flask import Blueprint, current_app, jsonify, render_template, request

from app.answer import answer_question_with_citations
from app.llm.base import LLMProviderError


routes = Blueprint("routes", __name__)


@routes.get("/")
def home():
    return render_template("index.html")


@routes.post("/api/ask")
def ask():
    payload = request.get_json(silent=True)
    question = payload.get("question") if isinstance(payload, dict) else None
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "Please enter a question."}), 400

    try:
        result = answer_question_with_citations(question)
    except (LLMProviderError, ValueError) as error:
        current_app.logger.warning(
            "Answer request failed (%s).",
            type(error).__name__,
        )
        return (
            jsonify(
                {
                    "error": (
                        "The answer service is temporarily unavailable. "
                        "Please try again."
                    )
                }
            ),
            503,
        )

    return jsonify(result)