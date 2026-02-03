"""
Error handlers for the Flask application.
Provides consistent error responses for all error types.
"""

import logging
from typing import TYPE_CHECKING

from flask import jsonify
from werkzeug.exceptions import HTTPException

from exceptions import (
    DataAnalystError,
    FileValidationError,
    UnsupportedFileTypeError,
    FileSizeExceededError,
    DataLoadError,
    LLMError,
    CodeExecutionError,
    AnalysisError,
    InvalidRequestError,
    ResourceNotFoundError,
)

if TYPE_CHECKING:
    from flask import Flask

logger = logging.getLogger(__name__)


def register_error_handlers(app: "Flask") -> None:
    """
    Register error handlers with the Flask application.

    Args:
        app: The Flask application.
    """

    @app.errorhandler(DataAnalystError)
    def handle_data_analyst_error(error: DataAnalystError):
        """Handle custom application errors."""
        logger.error(f"{error.__class__.__name__}: {error.message}")

        status_code = _get_status_code(error)

        return jsonify({
            "success": False,
            "error": {
                "type": error.__class__.__name__,
                "message": error.message,
                "details": error.details,
            }
        }), status_code

    @app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException):
        """Handle standard HTTP exceptions."""
        logger.warning(f"HTTP {error.code}: {error.description}")

        return jsonify({
            "success": False,
            "error": {
                "type": error.name,
                "message": error.description,
            }
        }), error.code

    @app.errorhandler(Exception)
    def handle_generic_exception(error: Exception):
        """Handle unexpected exceptions."""
        logger.exception(f"Unexpected error: {error}")

        # Don't expose internal error details in production
        if app.debug:
            message = str(error)
        else:
            message = "An unexpected error occurred"

        return jsonify({
            "success": False,
            "error": {
                "type": "InternalError",
                "message": message,
            }
        }), 500

    @app.errorhandler(400)
    def handle_bad_request(error):
        """Handle 400 Bad Request errors."""
        return jsonify({
            "success": False,
            "error": {
                "type": "BadRequest",
                "message": "Invalid request",
            }
        }), 400

    @app.errorhandler(404)
    def handle_not_found(error):
        """Handle 404 Not Found errors."""
        return jsonify({
            "success": False,
            "error": {
                "type": "NotFound",
                "message": "Resource not found",
            }
        }), 404

    @app.errorhandler(413)
    def handle_request_too_large(error):
        """Handle 413 Request Entity Too Large errors."""
        return jsonify({
            "success": False,
            "error": {
                "type": "FileTooLarge",
                "message": "File exceeds maximum allowed size",
            }
        }), 413

    @app.errorhandler(500)
    def handle_server_error(error):
        """Handle 500 Internal Server errors."""
        return jsonify({
            "success": False,
            "error": {
                "type": "InternalError",
                "message": "Internal server error",
            }
        }), 500


def _get_status_code(error: DataAnalystError) -> int:
    """
    Get the appropriate HTTP status code for an error.

    Args:
        error: The error.

    Returns:
        HTTP status code.
    """
    error_status_codes = {
        InvalidRequestError: 400,
        FileValidationError: 400,
        UnsupportedFileTypeError: 400,
        FileSizeExceededError: 413,
        ResourceNotFoundError: 404,
        DataLoadError: 422,
        LLMError: 503,
        CodeExecutionError: 422,
        AnalysisError: 422,
    }

    for error_type, status_code in error_status_codes.items():
        if isinstance(error, error_type):
            return status_code

    return 500
