"""
Custom exceptions for the AI Data Analyst application.
All exceptions inherit from a base exception for consistent handling.
"""

from typing import Optional, Any


class DataAnalystError(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        """Convert to dictionary for API responses."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


# Data Loading Exceptions
class DataLoadError(DataAnalystError):
    """Raised when data cannot be loaded from a file."""
    pass


class FileValidationError(DataAnalystError):
    """Raised when a file fails validation."""
    pass


class UnsupportedFileTypeError(FileValidationError):
    """Raised when an unsupported file type is encountered."""

    def __init__(self, file_extension: str, supported: list[str]) -> None:
        message = f"Unsupported file type: {file_extension}. Supported types: {', '.join(supported)}"
        super().__init__(message, {"extension": file_extension, "supported": supported})


class FileSizeExceededError(FileValidationError):
    """Raised when a file exceeds the maximum allowed size."""

    def __init__(self, file_size_mb: float, max_size_mb: float) -> None:
        message = f"File size ({file_size_mb:.1f}MB) exceeds maximum allowed ({max_size_mb}MB)"
        super().__init__(message, {"file_size_mb": file_size_mb, "max_size_mb": max_size_mb})


# Schema Extraction Exceptions
class SchemaExtractionError(DataAnalystError):
    """Raised when schema extraction fails."""
    pass


# LLM Exceptions
class LLMError(DataAnalystError):
    """Base exception for LLM-related errors."""
    pass


class LLMNotLoadedError(LLMError):
    """Raised when trying to use LLM before it's loaded."""

    def __init__(self) -> None:
        super().__init__("LLM model is not loaded")


class LLMGenerationError(LLMError):
    """Raised when LLM generation fails."""
    pass


class LLMTimeoutError(LLMError):
    """Raised when LLM generation times out."""

    def __init__(self, timeout_seconds: int) -> None:
        message = f"LLM generation timed out after {timeout_seconds} seconds"
        super().__init__(message, {"timeout_seconds": timeout_seconds})


# Code Execution Exceptions
class CodeExecutionError(DataAnalystError):
    """Base exception for code execution errors."""
    pass


class CodeValidationError(CodeExecutionError):
    """Raised when code fails validation checks."""

    def __init__(self, message: str, violations: list[str]) -> None:
        super().__init__(message, {"violations": violations})
        self.violations = violations


class CodeTimeoutError(CodeExecutionError):
    """Raised when code execution times out."""

    def __init__(self, timeout_seconds: int) -> None:
        message = f"Code execution timed out after {timeout_seconds} seconds"
        super().__init__(message, {"timeout_seconds": timeout_seconds})


class SandboxViolationError(CodeExecutionError):
    """Raised when code attempts a forbidden operation."""

    def __init__(self, operation: str) -> None:
        message = f"Sandbox violation: attempted forbidden operation '{operation}'"
        super().__init__(message, {"operation": operation})


# Analysis Exceptions
class AnalysisError(DataAnalystError):
    """Base exception for analysis errors."""
    pass


class NoSuitableAnalyzerError(AnalysisError):
    """Raised when no analyzer can handle the request."""

    def __init__(self, question_type: str) -> None:
        message = f"No analyzer available for question type: {question_type}"
        super().__init__(message, {"question_type": question_type})


class InsufficientDataError(AnalysisError):
    """Raised when there's not enough data for the requested analysis."""

    def __init__(self, required: int, available: int, analysis_type: str) -> None:
        message = (
            f"Insufficient data for {analysis_type}: "
            f"requires {required} rows, but only {available} available"
        )
        super().__init__(
            message,
            {"required": required, "available": available, "analysis_type": analysis_type},
        )


class ColumnNotFoundError(AnalysisError):
    """Raised when a referenced column doesn't exist."""

    def __init__(self, column_name: str, available_columns: list[str]) -> None:
        message = f"Column '{column_name}' not found"
        super().__init__(
            message,
            {"column_name": column_name, "available_columns": available_columns},
        )


# Classification Exceptions
class ClassificationError(DataAnalystError):
    """Raised when question classification fails."""
    pass


# API Exceptions
class APIError(DataAnalystError):
    """Base exception for API-related errors."""
    pass


class InvalidRequestError(APIError):
    """Raised when an API request is invalid."""

    def __init__(self, field: str, reason: str) -> None:
        message = f"Invalid request: {field} - {reason}"
        super().__init__(message, {"field": field, "reason": reason})


class ResourceNotFoundError(APIError):
    """Raised when a requested resource is not found."""

    def __init__(self, resource_type: str, resource_id: str) -> None:
        message = f"{resource_type} not found: {resource_id}"
        super().__init__(message, {"resource_type": resource_type, "resource_id": resource_id})
