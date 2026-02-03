"""
Interface for explanation generation.
Responsible for generating human-readable explanations of analysis results.
"""

from abc import ABC, abstractmethod

from models.analysis_result import AnalysisResult, Explanation


class IExplanationGenerator(ABC):
    """
    Interface for generating explanations of analysis results.
    Creates human-readable interpretations with reasoning and caveats.
    """

    @abstractmethod
    def generate_explanation(
        self,
        question: str,
        result: AnalysisResult,
        schema_context: str = "",
    ) -> Explanation:
        """
        Generate a human-readable explanation of the analysis result.

        Args:
            question: The original user question.
            result: The analysis result to explain.
            schema_context: Schema information for context.

        Returns:
            Explanation containing natural language answer, reasoning, and caveats.
        """
        pass

    @abstractmethod
    def generate_follow_up_suggestions(
        self,
        question: str,
        result: AnalysisResult,
    ) -> list[str]:
        """
        Generate suggested follow-up questions based on the analysis.

        Args:
            question: The original user question.
            result: The analysis result.

        Returns:
            List of suggested follow-up questions.
        """
        pass

    @abstractmethod
    def assess_confidence(
        self,
        result: AnalysisResult,
    ) -> float:
        """
        Assess the confidence level of the analysis result.

        Args:
            result: The analysis result to assess.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        pass
