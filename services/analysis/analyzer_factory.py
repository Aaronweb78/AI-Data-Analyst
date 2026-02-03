"""
Analyzer factory service.
Creates and selects appropriate analyzers based on request type.
Follows Open/Closed Principle - new analyzers can be added without modifying this class.
"""

import logging
from typing import Optional

from exceptions import NoSuitableAnalyzerError
from interfaces.i_analyzer import IAnalyzer
from models.analysis_request import AnalysisRequest
from models.question_type import QuestionType

logger = logging.getLogger(__name__)


class AnalyzerFactory:
    """
    Factory for creating and selecting analyzers.
    Maintains a registry of analyzers and selects the appropriate one based on request.
    """

    def __init__(self, analyzers: list[IAnalyzer]) -> None:
        """
        Initialize the factory with available analyzers.

        Args:
            analyzers: List of analyzer instances to register.
        """
        self._analyzers: list[IAnalyzer] = []
        for analyzer in analyzers:
            self.register_analyzer(analyzer)

    def register_analyzer(self, analyzer: IAnalyzer) -> None:
        """
        Register an analyzer with the factory.

        Args:
            analyzer: Analyzer instance to register.
        """
        self._analyzers.append(analyzer)
        logger.info(
            f"Registered analyzer: {analyzer.get_analyzer_name()} "
            f"for types: {[t.value for t in analyzer.get_supported_question_types()]}"
        )

    def get_analyzer(self, request: AnalysisRequest) -> IAnalyzer:
        """
        Get an appropriate analyzer for the request.

        Args:
            request: The analysis request.

        Returns:
            An analyzer that can handle the request.

        Raises:
            NoSuitableAnalyzerError: If no analyzer can handle the request.
        """
        if request.question_type is None:
            raise NoSuitableAnalyzerError("unknown (question type not classified)")

        # Find analyzers that can handle this request
        suitable_analyzers = [
            analyzer for analyzer in self._analyzers
            if analyzer.can_handle(request)
        ]

        if not suitable_analyzers:
            raise NoSuitableAnalyzerError(request.question_type.value)

        # Return the first suitable analyzer
        # In more complex scenarios, could add priority/scoring logic
        analyzer = suitable_analyzers[0]
        logger.info(
            f"Selected {analyzer.get_analyzer_name()} for "
            f"question type: {request.question_type.value}"
        )
        return analyzer

    def get_analyzer_for_type(self, question_type: QuestionType) -> Optional[IAnalyzer]:
        """
        Get an analyzer that supports a specific question type.

        Args:
            question_type: The question type to find an analyzer for.

        Returns:
            An analyzer that supports the type, or None if not found.
        """
        for analyzer in self._analyzers:
            if question_type in analyzer.get_supported_question_types():
                return analyzer
        return None

    def get_all_analyzers(self) -> list[IAnalyzer]:
        """Get all registered analyzers."""
        return list(self._analyzers)

    def get_analyzer_info(self) -> list[dict]:
        """
        Get information about all registered analyzers.

        Returns:
            List of dictionaries with analyzer information.
        """
        return [
            {
                "name": analyzer.get_analyzer_name(),
                "supported_types": [t.value for t in analyzer.get_supported_question_types()],
                "capabilities": analyzer.get_capabilities(),
            }
            for analyzer in self._analyzers
        ]

    def get_supported_question_types(self) -> list[QuestionType]:
        """Get all question types supported by registered analyzers."""
        types = set()
        for analyzer in self._analyzers:
            types.update(analyzer.get_supported_question_types())
        return list(types)
