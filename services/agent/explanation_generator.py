"""
Explanation generator service.
Generates human-readable explanations of analysis results.
"""

import logging
from typing import Any

from interfaces.i_explanation_generator import IExplanationGenerator
from models.analysis_result import AnalysisResult, Explanation
from models.question_type import QuestionType
from services.execution.result_formatter import ResultFormatter
from services.llm.llm_provider import LLMProvider
from services.llm.prompt_builder import PromptBuilder
from services.llm.response_parser import ResponseParser

logger = logging.getLogger(__name__)


class ExplanationGenerator(IExplanationGenerator):
    """
    Generates human-readable explanations of analysis results.
    Uses LLM when available, falls back to template-based explanations.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        prompt_builder: PromptBuilder,
        response_parser: ResponseParser,
    ) -> None:
        """
        Initialize the explanation generator.

        Args:
            llm_provider: LLM provider for generating explanations.
            prompt_builder: Prompt builder for creating prompts.
            response_parser: Parser for LLM responses.
        """
        self._llm_provider = llm_provider
        self._prompt_builder = prompt_builder
        self._response_parser = response_parser
        self._result_formatter = ResultFormatter()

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
            Explanation with answer, reasoning, and caveats.
        """
        logger.info("Generating explanation for analysis result")

        # Format the result for explanation
        result_text = self._format_result_for_explanation(result)

        # Try LLM-based explanation
        if self._llm_provider.is_loaded():
            try:
                explanation = self._generate_with_llm(
                    question, result, result_text
                )
                if explanation.answer:
                    return explanation
            except Exception as e:
                logger.warning(f"LLM explanation generation failed: {e}")

        # Fall back to template-based explanation
        return self._generate_template_explanation(question, result, result_text)

    def _generate_with_llm(
        self,
        question: str,
        result: AnalysisResult,
        result_text: str,
    ) -> Explanation:
        """Generate explanation using LLM."""
        prompt = self._prompt_builder.build_explanation_prompt(
            question=question,
            code=result.generated_code,
            result=result_text,
            question_type=result.question_type,
        )

        response = self._llm_provider.generate(
            prompt,
            max_tokens=500,
            stop_sequences=["<|im_end|>"],
        )

        return self._response_parser.parse_explanation_response(response)

    def _generate_template_explanation(
        self,
        question: str,
        result: AnalysisResult,
        result_text: str,
    ) -> Explanation:
        """Generate explanation using templates."""
        if not result.success:
            return Explanation(
                answer=f"I wasn't able to complete the analysis. Error: {result.execution_result.error_message}",
                reasoning="The analysis code encountered an error during execution.",
                caveats=["Please check the data and try rephrasing your question."],
                confidence=0.0,
                follow_up_suggestions=[
                    "Can you show me the data structure?",
                    "What columns are available?",
                ],
            )

        # Generate answer based on question type
        answer = self._generate_answer(result, result_text)
        reasoning = self._generate_reasoning(result)
        caveats = self._generate_caveats(result)
        follow_ups = self.generate_follow_up_suggestions(question, result)
        confidence = self.assess_confidence(result)

        return Explanation(
            answer=answer,
            reasoning=reasoning,
            caveats=caveats,
            confidence=confidence,
            follow_up_suggestions=follow_ups,
        )

    def _generate_answer(self, result: AnalysisResult, result_text: str) -> str:
        """Generate the main answer."""
        output = result.execution_result.output

        # Handle different output types
        if output is None:
            return "No result was produced by the analysis."

        # Scalar value
        if isinstance(output, (int, float)):
            if isinstance(output, float):
                return f"The answer is {output:,.2f}"
            return f"The answer is {output:,}"

        # For complex results, summarize
        if hasattr(output, "__len__"):
            if len(output) == 0:
                return "The analysis returned no results."
            elif len(output) == 1:
                return f"The result is: {result_text}"

        return f"Here are the results:\n\n{result_text}"

    def _generate_reasoning(self, result: AnalysisResult) -> str:
        """Generate reasoning/methodology explanation."""
        question_type = result.question_type

        type_descriptions = {
            QuestionType.DESCRIPTIVE: "I performed a descriptive analysis to summarize the data.",
            QuestionType.DIAGNOSTIC: "I performed a diagnostic analysis to understand patterns and relationships.",
            QuestionType.PREDICTIVE: "I performed a predictive analysis using statistical modeling.",
            QuestionType.COMPARATIVE: "I performed a comparative analysis to identify differences.",
            QuestionType.EXPLORATORY: "I explored the data to provide an overview.",
        }

        base_reasoning = type_descriptions.get(
            question_type,
            "I analyzed the data to answer your question."
        )

        # Add analyzer info
        return f"{base_reasoning} Using {result.analyzer_used}."

    def _generate_caveats(self, result: AnalysisResult) -> list[str]:
        """Generate caveats and limitations."""
        caveats = []

        # Add type-specific caveats
        if result.question_type == QuestionType.PREDICTIVE:
            caveats.append(
                "Predictions are based on historical patterns and may not account for future changes."
            )
            caveats.append(
                "Consider the confidence interval when interpreting predictions."
            )

        if result.question_type == QuestionType.DIAGNOSTIC:
            caveats.append(
                "Correlation does not imply causation."
            )

        # Check for potential data issues
        if result.raw_data:
            raw = result.raw_data
            if isinstance(raw, dict) and raw.get("type") == "dataframe":
                if raw.get("value", {}).get("truncated"):
                    caveats.append("Results were truncated for display.")

        return caveats

    def generate_follow_up_suggestions(
        self,
        question: str,
        result: AnalysisResult,
    ) -> list[str]:
        """Generate suggested follow-up questions."""
        suggestions = []
        question_type = result.question_type

        # Type-specific suggestions
        if question_type == QuestionType.DESCRIPTIVE:
            suggestions.extend([
                "What trends do you see over time?",
                "How does this break down by category?",
                "What are the outliers in this data?",
            ])
        elif question_type == QuestionType.DIAGNOSTIC:
            suggestions.extend([
                "What factors most strongly influence this?",
                "Are there any anomalies to investigate?",
                "Can you predict future values?",
            ])
        elif question_type == QuestionType.PREDICTIVE:
            suggestions.extend([
                "What assumptions does this prediction make?",
                "How accurate has the model been historically?",
                "What factors could change this forecast?",
            ])
        elif question_type == QuestionType.COMPARATIVE:
            suggestions.extend([
                "What explains the differences between groups?",
                "Which group is performing best?",
                "How has this comparison changed over time?",
            ])
        else:
            suggestions.extend([
                "What's the summary of key metrics?",
                "Are there any notable patterns?",
                "Can you show this over time?",
            ])

        return suggestions[:3]

    def assess_confidence(self, result: AnalysisResult) -> float:
        """Assess confidence level of the result."""
        confidence = 0.7  # Base confidence

        if not result.success:
            return 0.0

        # Boost for successful execution
        confidence += 0.1

        # Check result validity
        output = result.execution_result.output
        if output is not None:
            if isinstance(output, (int, float)) and not (
                isinstance(output, float) and (
                    output != output or  # NaN check
                    output == float("inf") or
                    output == float("-inf")
                )
            ):
                confidence += 0.1

        # Cap at 0.95
        return min(confidence, 0.95)

    def _format_result_for_explanation(self, result: AnalysisResult) -> str:
        """Format the result for use in explanation."""
        output = result.execution_result.output

        if output is None:
            return "No result"

        return self._result_formatter.format_for_explanation(output)
