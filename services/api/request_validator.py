"""
Request validation service.
Validates incoming API requests.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from werkzeug.datastructures import FileStorage

from config import DataConfig
from exceptions import InvalidRequestError, FileSizeExceededError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)


class RequestValidator:
    """
    Validates API requests.
    Ensures requests meet requirements before processing.
    """

    def __init__(self, config: DataConfig) -> None:
        """
        Initialize the request validator.

        Args:
            config: Data configuration for validation rules.
        """
        self._config = config
        self._allowed_extensions = set(config.allowed_extensions)
        self._max_file_size_bytes = config.max_file_size_mb * 1024 * 1024

    def validate_upload_request(self, file: Optional[FileStorage]) -> tuple[bool, str]:
        """
        Validate a file upload request.

        Args:
            file: The uploaded file.

        Returns:
            Tuple of (is_valid, error_message).
        """
        if file is None or file.filename == "":
            return False, "No file provided"

        # Check filename
        if not file.filename:
            return False, "Invalid filename"

        # Check extension
        extension = self._get_extension(file.filename)
        if extension not in self._allowed_extensions:
            return False, (
                f"Unsupported file type: {extension}. "
                f"Supported: {', '.join(sorted(self._allowed_extensions))}"
            )

        # Check file size (if possible)
        file.seek(0, 2)  # Seek to end
        size = file.tell()
        file.seek(0)  # Reset

        if size > self._max_file_size_bytes:
            size_mb = size / (1024 * 1024)
            max_mb = self._max_file_size_bytes / (1024 * 1024)
            return False, f"File size ({size_mb:.1f}MB) exceeds maximum ({max_mb:.0f}MB)"

        if size == 0:
            return False, "File is empty"

        return True, ""

    def validate_upload_request_or_raise(self, file: Optional[FileStorage]) -> None:
        """
        Validate upload request and raise exception if invalid.

        Args:
            file: The uploaded file.

        Raises:
            InvalidRequestError: If the request is invalid.
        """
        is_valid, error = self.validate_upload_request(file)
        if not is_valid:
            raise InvalidRequestError("file", error)

    def validate_ask_request(self, data: dict) -> tuple[bool, str]:
        """
        Validate an ask (question) request.

        Args:
            data: The request data.

        Returns:
            Tuple of (is_valid, error_message).
        """
        # Check for question
        question = data.get("question", "").strip()
        if not question:
            return False, "Question is required"

        if len(question) < 3:
            return False, "Question is too short"

        if len(question) > 2000:
            return False, "Question exceeds maximum length (2000 characters)"

        # Check for data reference
        data_id = data.get("data_id")
        if not data_id:
            return False, "data_id is required"

        return True, ""

    def validate_ask_request_or_raise(self, data: dict) -> None:
        """
        Validate ask request and raise exception if invalid.

        Args:
            data: The request data.

        Raises:
            InvalidRequestError: If the request is invalid.
        """
        is_valid, error = self.validate_ask_request(data)
        if not is_valid:
            field = "question" if "question" in error.lower() else "data_id"
            raise InvalidRequestError(field, error)

    def validate_json_request(self, data: Any) -> tuple[bool, str]:
        """
        Validate that request contains valid JSON data.

        Args:
            data: The parsed JSON data.

        Returns:
            Tuple of (is_valid, error_message).
        """
        if data is None:
            return False, "Request body must be valid JSON"

        if not isinstance(data, dict):
            return False, "Request body must be a JSON object"

        return True, ""

    def sanitize_question(self, question: str) -> str:
        """
        Sanitize a question string.

        Args:
            question: The raw question.

        Returns:
            Sanitized question.
        """
        # Strip whitespace
        question = question.strip()

        # Remove potential injection patterns (basic)
        # Note: The sandbox provides the main security layer
        question = question.replace("\x00", "")

        return question

    def _get_extension(self, filename: str) -> str:
        """Get the file extension from a filename."""
        return Path(filename).suffix.lower()

    @property
    def allowed_extensions(self) -> list[str]:
        """Get list of allowed file extensions."""
        return sorted(self._allowed_extensions)

    @property
    def max_file_size_mb(self) -> float:
        """Get maximum file size in MB."""
        return self._max_file_size_bytes / (1024 * 1024)
