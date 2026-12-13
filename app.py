"""
Morphing Attack Detection (MAD) Application.
Modular Flask Application Factory and Entry Point.
"""

import logging
from typing import Any, Optional, Tuple
from flask import Flask, jsonify, render_template, request

import config
from database.db import init_db
from routes import dashboard_bp, live_bp, mad_bp
from services.mad_service import MADService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(test_config: Optional[dict] = None) -> Flask:
    """Application factory for the MAD web application."""
    app = Flask(__name__, static_folder="static", template_folder="templates")

    # Load configuration
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["SECRET_KEY"] = config.SECRET_KEY

    if test_config:
        app.config.update(test_config)

    # Initialize SQLite database
    init_db()

    # Pre-warm MAD model singleton once per process
    mad_service = MADService.get_instance()
    if mad_service.is_ready:
        logger.info("MAD inference model initialized and ready.")
    else:
        logger.warning("MAD inference model could not be initialized.")

    # Register modular Blueprints
    app.register_blueprint(mad_bp)
    app.register_blueprint(live_bp)
    app.register_blueprint(dashboard_bp)

    # Error handlers
    @app.errorhandler(413)
    def file_too_large(_error: Exception) -> Tuple[Any, int]:
        if request.path.startswith("/api/"):
            return jsonify({
                "status": "Error",
                "success": False,
                "error": "File is too large. Maximum allowed size is 10 MB.",
            }), 413
        return render_template(
            "index.html",
            message="File is too large. Maximum allowed size is 10 MB.",
            message_type="error",
            model_ready=mad_service.is_ready,
            checkpoint_info=mad_service.checkpoint_info,
            face_alignment_enabled=config.ENABLE_FACE_ALIGNMENT,
        ), 413

    @app.errorhandler(404)
    def not_found(_error: Exception) -> Tuple[Any, int]:
        if request.path.startswith("/api/"):
            return jsonify({
                "status": "Error",
                "success": False,
                "error": "The requested API endpoint was not found.",
            }), 404
        return render_template(
            "index.html",
            message="The requested page was not found.",
            message_type="error",
            model_ready=mad_service.is_ready,
            checkpoint_info=mad_service.checkpoint_info,
            face_alignment_enabled=config.ENABLE_FACE_ALIGNMENT,
        ), 404

    return app


if __name__ == "__main__":
    app = create_app()
    logger.info("Starting MAD application server (debug=%s)...", config.DEBUG)
    app.run(host="127.0.0.1", port=5000, debug=config.DEBUG)