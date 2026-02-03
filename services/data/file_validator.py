"""
File validation service.
Validates uploaded files for type, size, and basic integrity.
Single Responsibility: Only validates files, does not load them.
"""

import logging
import os
from pathlib import Path
from typing import Union

from config import DataConfig
from exceptions import (
    FileValidationError,
    UnsupportedFileTypeError,
    FileSizeExceededError,
)

logger = logging.getLogger(__name__)


class FileValidator:
    """
    Validates files before processing.
    Checks file extension, size, and basic integrity.
    """

    def __init__(self, config: DataConfig) -> None:
        """
        Initialize the file validator.

        Args:
            config: Data configuration containing validation settings.
        """
        self._allowed_extensions = set(config.allowed_extensions)
        self._max_file_size_bytes = config.max_file_size_mb * 1024 * 1024

    def validate(self, file_path: Union[str, Path]) -> tuple[bool, list[str]]:
        """
        Validate a file for processing.

        Args:
            file_path: Path to the file to validate.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        file_path = Path(file_path)
        errors: list[str] = []

        # Check existence
        if not file_path.exists():
            errors.append(f"File not found: {file_path}")
            return False, errors

        # Check if it's a file (not directory)
        if not file_path.is_file():
            errors.append(f"Path is not a file: {file_path}")
            return False, errors

        # Check extension
        ext_error = self._validate_extension(file_path)
        if ext_error:
            errors.append(ext_error)

        # Check file size
        size_error = self._validate_size(file_path)
        if size_error:
            errors.append(size_error)

        # Check readability
        read_error = self._validate_readable(file_path)
        if read_error:
            errors.append(read_error)

        return len(errors) == 0, errors

    def validate_or_raise(self, file_path: Union[str, Path]) -> None:
        """
        Validate a file and raise an exception if invalid.

        Args:
            file_path: Path to the file to validate.

        Raises:
            FileValidationError: If validation fails.
            UnsupportedFileTypeError: If file type is not supported.
            FileSizeExceededError: If file is too large.
        """
        file_path = Path(file_path)

        # Check existence
        if not file_path.exists():
            raise FileValidationError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise FileValidationError(f"Path is not a file: {file_path}")

        # Check extension
        extension = file_path.suffix.lower()
        if extension not in self._allowed_extensions:
            raise UnsupportedFileTypeError(extension, list(self._allowed_extensions))

        # Check file size
        file_size = file_path.stat().st_size
        if file_size > self._max_file_size_bytes:
            file_size_mb = file_size / (1024 * 1024)
            max_size_mb = self._max_file_size_bytes / (1024 * 1024)
            raise FileSizeExceededError(file_size_mb, max_size_mb)

        # Check readability
        if not os.access(file_path, os.R_OK):
            raise FileValidationError(f"File is not readable: {file_path}")

    def _validate_extension(self, file_path: Path) -> str | None:
        """Check if file extension is supported."""
        extension = file_path.suffix.lower()
        if extension not in self._allowed_extensions:
            return (
                f"Unsupported file type: {extension}. "
                f"Supported types: {', '.join(sorted(self._allowed_extensions))}"
            )
        return None

    def _validate_size(self, file_path: Path) -> str | None:
        """Check if file size is within limits."""
        try:
            file_size = file_path.stat().st_size
            if file_size > self._max_file_size_bytes:
                file_size_mb = file_size / (1024 * 1024)
                max_size_mb = self._max_file_size_bytes / (1024 * 1024)
                return (
                    f"File size ({file_size_mb:.1f}MB) exceeds "
                    f"maximum allowed ({max_size_mb:.0f}MB)"
                )
            if file_size == 0:
                return "File is empty"
        except OSError as e:
            return f"Cannot read file size: {e}"
        return None

    def _validate_readable(self, file_path: Path) -> str | None:
        """Check if file is readable."""
        if not os.access(file_path, os.R_OK):
            return f"File is not readable: {file_path}"
        return None

    def get_file_info(self, file_path: Union[str, Path]) -> dict:
        """
        Get information about a file.

        Args:
            file_path: Path to the file.

        Returns:
            Dictionary with file information.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            return {"exists": False, "path": str(file_path)}

        stat = file_path.stat()
        return {
            "exists": True,
            "path": str(file_path),
            "name": file_path.name,
            "extension": file_path.suffix.lower(),
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "is_supported": file_path.suffix.lower() in self._allowed_extensions,
            "is_readable": os.access(file_path, os.R_OK),
        }

    @property
    def allowed_extensions(self) -> list[str]:
        """Get list of allowed file extensions."""
        return sorted(self._allowed_extensions)

    @property
    def max_file_size_mb(self) -> float:
        """Get maximum file size in MB."""
        return self._max_file_size_bytes / (1024 * 1024)
