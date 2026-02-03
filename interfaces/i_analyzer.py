"""
Interface for data analysis operations.
Responsible for performing different types of data analysis.
"""

from abc import ABC, abstractmethod

from models.analysis_request import AnalysisRequest
from models.analysis_result import AnalysisResult
from models.question_type import QuestionType


class IAnalyzer(ABC):
    """
    Interface for data analyzers.
    Implementations handle specific types of analysis (descriptive, diagnostic, predictive).
    Follows Open/Closed Principle - new analyzers can be added without modifying existing code.
    """

    @abstractmethod
    def can_handle(self, request: AnalysisRequest) -> bool:
        """
        Check if this analyzer can handle the given request.

        Args:
            request: The analysis request to check.

        Returns:
            True if this analyzer can handle the request.
        """
        pass

    @abstractmethod
    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """
        Perform the analysis.

        Args:
            request: The analysis request containing question, data, and schema.

        Returns:
            AnalysisResult containing the answer, code, results, and metadata.

        Raises:
            AnalysisError: If the analysis fails.
        """
        pass

    @abstractmethod
    def get_supported_question_types(self) -> list[QuestionType]:
        """
        Get list of question types this analyzer supports.

        Returns:
            List of supported QuestionType values.
        """
        pass

    @abstractmethod
    def get_analyzer_name(self) -> str:
        """
        Get the name of this analyzer.

        Returns:
            Human-readable name for the analyzer.
        """
        pass

    @abstractmethod
    def get_capabilities(self) -> list[str]:
        """
        Get list of capabilities this analyzer provides.

        Returns:
            List of capability descriptions.
        """
        pass
