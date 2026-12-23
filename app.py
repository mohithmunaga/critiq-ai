"""CritiQ AI — Flask Application Entry Point."""

import os

from flask import Flask

from backend.database import init_db
from backend.predictor import ModelRegistry
from backend.routes import api_bp, web_bp
from config import STATIC_DIR, TEMPLATES_DIR


def create_app(load_models: bool = True) -> Flask:
    """Create and configure the CritiQ AI Flask application."""
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    init_db()

    registry = ModelRegistry()
    if load_models:
        registry.load_all()
    app.config["MODEL_REGISTRY"] = registry

    app.register_blueprint(web_bp)
    app.register_blueprint(api_bp)

    return app


if __name__ == "__main__":
    application = create_app(load_models=True)
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    application.run(host="127.0.0.1", port=port, debug=debug_mode, use_reloader=False)
