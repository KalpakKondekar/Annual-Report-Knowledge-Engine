"""Flask application entry point."""

from flask import Flask

from app.routes import routes
from app.vector_store import get_collection


def create_app() -> Flask:
    flask_app = Flask(
        __name__,
        template_folder="app/templates",
        static_folder="static",
    )
    collection = get_collection()
    if collection.count() == 0:
        flask_app.logger.warning(
            "The persistent ChromaDB collection is empty; run ingest.py once."
        )
    flask_app.register_blueprint(routes)
    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)