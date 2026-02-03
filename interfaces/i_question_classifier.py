"""
Interface for question classification.
Responsible for determining the type and intent of user questions.
"""

from abc import ABC, abstractmethod

from models.question_type import QuestionType, ClassificationResult


class IQuestionClassifier(ABC):
    """
    Interface for classifying user questions.
    Determines the type of analysis needed based on the question.
    """

    @abstractmethod
    def classify(self, question: str, schema_context: str = "") -> ClassificationResult:
        """
        Classify a user question to determine the type of analysis needed.

        Args:
            question: The user's natural language question.
            schema_context: Optional schema information for context.

        Returns:
            ClassificationResult containing the question type, confidence, and extracted entities.
        """
        pass

    @abstractmethod
    def extract_entities(self, question: str, schema_context: str = "") -> dict:
        """
        Extract relevant entities from the question (column names, values, operations).

        Args:
            question: The user's natural language question.
            schema_context: Optional schema information for context.

        Returns:
            Dictionary of extracted entities (columns, values, operations, etc.).
        """
        pass

    @abstractmethod
    def get_supported_question_types(self) -> list[QuestionType]:
        """
        Get all question types the classifier can identify.

        Returns:
            List of supported QuestionType values.
        """
        pass
