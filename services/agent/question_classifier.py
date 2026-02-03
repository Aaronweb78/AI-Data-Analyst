"""
Question classifier service.
Classifies user questions to determine the type of analysis needed.
"""

import logging
import re
from typing import Optional

from interfaces.i_question_classifier import IQuestionClassifier
from models.question_type import QuestionType, ClassificationResult
from services.llm.llm_provider import LLMProvider
from services.llm.prompt_builder import PromptBuilder
from services.llm.response_parser import ResponseParser

logger = logging.getLogger(__name__)


class QuestionClassifier(IQuestionClassifier):
    """
    Classifies user questions to determine analysis type.
    Uses LLM when available, falls back to rule-based classification.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        prompt_builder: PromptBuilder,
        response_parser: ResponseParser,
    ) -> None:
        """
        Initialize the question classifier.

        Args:
            llm_provider: LLM provider for classification.
            prompt_builder: Prompt builder for creating prompts.
            response_parser: Parser for LLM responses.
        """
        self._llm_provider = llm_provider
        self._prompt_builder = prompt_builder
        self._response_parser = response_parser

        # Keywords for rule-based classification
        self._descriptive_keywords = [
            "how many", "count", "total", "sum", "average", "mean",
            "what is", "what are", "show", "list", "display",
            "number of", "percentage", "proportion", "distribution",
            "frequency", "statistics", "describe", "summary",
        ]

        self._diagnostic_keywords = [
            "why", "cause", "reason", "factor", "affect",
            "correlat", "relationship", "related", "impact",
            "influence", "driver", "pattern", "anomaly", "outlier",
            "unusual", "strange", "trend", "change over",
        ]

        self._predictive_keywords = [
            "predict", "forecast", "future", "will", "expect",
            "next", "project", "estimate future", "growth rate",
            "cagr", "regression", "model", "if we", "what if",
        ]

        self._comparative_keywords = [
            "compare", "versus", "vs", "difference", "between",
            "higher than", "lower than", "more than", "less than",
            "best", "worst", "top", "bottom", "ranking",
        ]

        self._exploratory_keywords = [
            "tell me about", "what columns", "what data",
            "explore", "overview", "structure", "schema",
            "what types", "what kind", "understand",
        ]

    def classify(self, question: str, schema_context: str = "") -> ClassificationResult:
        """
        Classify a user question.

        Args:
            question: The user's question.
            schema_context: Optional schema information for context.

        Returns:
            ClassificationResult with question type and confidence.
        """
        logger.info(f"Classifying question: {question[:50]}...")

        # Try LLM classification first
        if self._llm_provider.is_loaded():
            try:
                result = self._classify_with_llm(question, schema_context)
                if result.confidence >= 0.5:
                    logger.info(
                        f"LLM classification: {result.question_type.value} "
                        f"(confidence: {result.confidence:.2f})"
                    )
                    return result
            except Exception as e:
                logger.warning(f"LLM classification failed: {e}")

        # Fall back to rule-based classification
        result = self._classify_rule_based(question)
        logger.info(
            f"Rule-based classification: {result.question_type.value} "
            f"(confidence: {result.confidence:.2f})"
        )
        return result

    def _classify_with_llm(
        self, question: str, schema_context: str
    ) -> ClassificationResult:
        """Classify using the LLM."""
        prompt = self._prompt_builder.build_classification_prompt(
            question, schema_context
        )

        response = self._llm_provider.generate(
            prompt,
            max_tokens=100,
            stop_sequences=["<|im_end|>"],
        )

        return self._response_parser.parse_classification_response(response)

    def _classify_rule_based(self, question: str) -> ClassificationResult:
        """
        Classify using rule-based keyword matching.

        Args:
            question: The question to classify.

        Returns:
            ClassificationResult with type and confidence.
        """
        question_lower = question.lower()

        # Count keyword matches for each type
        scores = {
            QuestionType.DESCRIPTIVE: self._count_matches(
                question_lower, self._descriptive_keywords
            ),
            QuestionType.DIAGNOSTIC: self._count_matches(
                question_lower, self._diagnostic_keywords
            ),
            QuestionType.PREDICTIVE: self._count_matches(
                question_lower, self._predictive_keywords
            ),
            QuestionType.COMPARATIVE: self._count_matches(
                question_lower, self._comparative_keywords
            ),
            QuestionType.EXPLORATORY: self._count_matches(
                question_lower, self._exploratory_keywords
            ),
        }

        # Find the type with highest score
        max_score = max(scores.values())
        if max_score == 0:
            # Default to descriptive if no matches
            return ClassificationResult(
                question_type=QuestionType.DESCRIPTIVE,
                confidence=0.3,
                reasoning="No clear keywords found, defaulting to descriptive",
            )

        # Get the winning type
        winning_type = max(scores.keys(), key=lambda t: scores[t])

        # Calculate confidence based on score difference
        total_score = sum(scores.values())
        confidence = scores[winning_type] / total_score if total_score > 0 else 0.5

        # Get alternative types
        alternatives = [
            (t, scores[t] / total_score if total_score > 0 else 0)
            for t in scores.keys()
            if t != winning_type and scores[t] > 0
        ]
        alternatives.sort(key=lambda x: x[1], reverse=True)

        return ClassificationResult(
            question_type=winning_type,
            confidence=min(confidence + 0.3, 0.95),  # Boost confidence a bit
            reasoning=f"Matched {scores[winning_type]} {winning_type.value} keywords",
            alternative_types=alternatives[:2],
        )

    def _count_matches(self, text: str, keywords: list[str]) -> int:
        """Count how many keywords appear in the text."""
        count = 0
        for keyword in keywords:
            if keyword in text:
                count += 1
        return count

    def extract_entities(self, question: str, schema_context: str = "") -> dict:
        """
        Extract entities from the question.

        Args:
            question: The user's question.
            schema_context: Optional schema information.

        Returns:
            Dictionary of extracted entities.
        """
        # Try LLM extraction if available
        if self._llm_provider.is_loaded():
            try:
                # For now, use simple rule-based extraction
                # LLM extraction can be added later
                pass
            except Exception:
                pass

        # Rule-based entity extraction
        return self._extract_entities_rule_based(question)

    def _extract_entities_rule_based(self, question: str) -> dict:
        """
        Extract entities using rules and patterns.

        Args:
            question: The question to analyze.

        Returns:
            Dictionary of extracted entities.
        """
        entities = {
            "columns": [],
            "operations": [],
            "filters": {},
            "time_period": None,
            "groupings": [],
            "numbers": [],
        }

        question_lower = question.lower()

        # Extract operations
        operations = []
        if any(w in question_lower for w in ["count", "how many", "number of"]):
            operations.append("count")
        if any(w in question_lower for w in ["sum", "total"]):
            operations.append("sum")
        if any(w in question_lower for w in ["average", "mean", "avg"]):
            operations.append("average")
        if any(w in question_lower for w in ["max", "maximum", "highest", "top"]):
            operations.append("max")
        if any(w in question_lower for w in ["min", "minimum", "lowest", "bottom"]):
            operations.append("min")
        if "group" in question_lower or " by " in question_lower:
            operations.append("groupby")

        entities["operations"] = operations

        # Extract numbers
        numbers = re.findall(r"\b\d+(?:\.\d+)?\b", question)
        entities["numbers"] = [float(n) if "." in n else int(n) for n in numbers]

        # Extract time periods
        time_patterns = [
            (r"last (\d+) (day|week|month|year)s?", "last_n"),
            (r"this (day|week|month|year)", "current"),
            (r"(january|february|march|april|may|june|july|august|september|october|november|december)", "month"),
            (r"20\d{2}", "year"),
        ]

        for pattern, period_type in time_patterns:
            match = re.search(pattern, question_lower)
            if match:
                entities["time_period"] = {"type": period_type, "value": match.group(0)}
                break

        return entities

    def get_supported_question_types(self) -> list[QuestionType]:
        """Get all supported question types."""
        return list(QuestionType)
