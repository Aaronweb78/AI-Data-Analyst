"""
Analysis request model representing a user's analysis query.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

import pandas as pd

from models.data_schema import DataSchema
from models.question_type import QuestionType


@dataclass
class AnalysisRequest:
    """
    Represents a request for data analysis.
    Contains all information needed to perform an analysis.
    """

    question: str
    data: pd.DataFrame
    schema: DataSchema
    question_type: Optional[QuestionType] = None
    request_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    context: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the request after initialization."""
        if not self.question or not self.question.strip():
            raise ValueError("Question cannot be empty")
        if self.data is None or self.data.empty:
            raise ValueError("Data cannot be empty")

    @property
    def row_count(self) -> int:
        """Get the number of rows in the data."""
        return len(self.data)

    @property
    def column_count(self) -> int:
        """Get the number of columns in the data."""
        return len(self.data.columns)

    @property
    def column_names(self) -> list[str]:
        """Get list of column names."""
        return list(self.data.columns)

    def get_option(self, key: str, default: Any = None) -> Any:
        """
        Get an option value with a default.

        Args:
            key: Option key to retrieve.
            default: Default value if not found.

        Returns:
            Option value or default.
        """
        return self.options.get(key, default)

    def with_question_type(self, question_type: QuestionType) -> "AnalysisRequest":
        """
        Create a new request with the specified question type.

        Args:
            question_type: The classified question type.

        Returns:
            New AnalysisRequest with the question type set.
        """
        return AnalysisRequest(
            question=self.question,
            data=self.data,
            schema=self.schema,
            question_type=question_type,
            request_id=self.request_id,
            created_at=self.created_at,
            context=self.context.copy(),
            options=self.options.copy(),
        )

    def to_dict(self) -> dict:
        """
        Convert to dictionary representation (without data).

        Returns:
            Dictionary representation of the request metadata.
        """
        return {
            "request_id": self.request_id,
            "question": self.question,
            "question_type": self.question_type.value if self.question_type else None,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "column_names": self.column_names,
            "created_at": self.created_at.isoformat(),
            "options": self.options,
        }
