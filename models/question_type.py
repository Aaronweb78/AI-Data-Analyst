"""
Question type enumeration and classification result model.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class QuestionType(Enum):
    """
    Enumeration of question types for classification.
    Each type maps to a different analysis approach.
    """

    DESCRIPTIVE = "descriptive"  # What happened? (counts, sums, aggregations)
    DIAGNOSTIC = "diagnostic"  # Why did it happen? (correlations, trends)
    PREDICTIVE = "predictive"  # What will happen? (forecasting, regression)
    PRESCRIPTIVE = "prescriptive"  # What should we do? (recommendations)
    COMPARATIVE = "comparative"  # How does X compare to Y?
    EXPLORATORY = "exploratory"  # Tell me about the data

    @classmethod
    def from_string(cls, value: str) -> "QuestionType":
        """
        Convert a string to a QuestionType.

        Args:
            value: String representation of the question type.

        Returns:
            Corresponding QuestionType enum value.

        Raises:
            ValueError: If the string doesn't match any question type.
        """
        value_lower = value.lower().strip()
        for qt in cls:
            if qt.value == value_lower:
                return qt
        raise ValueError(f"Unknown question type: {value}")

    def get_description(self) -> str:
        """Get a human-readable description of this question type."""
        descriptions = {
            QuestionType.DESCRIPTIVE: "Questions about what happened (counts, sums, averages)",
            QuestionType.DIAGNOSTIC: "Questions about why things happened (correlations, trends)",
            QuestionType.PREDICTIVE: "Questions about what will happen (forecasts, predictions)",
            QuestionType.PRESCRIPTIVE: "Questions about what actions to take (recommendations)",
            QuestionType.COMPARATIVE: "Questions comparing different groups or values",
            QuestionType.EXPLORATORY: "Questions exploring the data structure and content",
        }
        return descriptions.get(self, "Unknown question type")


@dataclass
class ClassificationResult:
    """
    Result of question classification.
    Contains the determined type, confidence, and extracted entities.
    """

    question_type: QuestionType
    confidence: float  # 0.0 to 1.0
    extracted_entities: dict = field(default_factory=dict)
    reasoning: str = ""
    alternative_types: list[tuple[QuestionType, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate confidence is in valid range."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")

    @property
    def is_high_confidence(self) -> bool:
        """Check if the classification has high confidence (>= 0.8)."""
        return self.confidence >= 0.8

    @property
    def primary_columns(self) -> list[str]:
        """Get the primary columns extracted from the question."""
        return self.extracted_entities.get("columns", [])

    @property
    def operations(self) -> list[str]:
        """Get the operations extracted from the question."""
        return self.extracted_entities.get("operations", [])

    @property
    def filters(self) -> dict:
        """Get the filters extracted from the question."""
        return self.extracted_entities.get("filters", {})
