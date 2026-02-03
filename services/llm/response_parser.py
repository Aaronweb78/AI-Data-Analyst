"""
Response parser service.
Parses and extracts structured information from LLM outputs.
Single Responsibility: Only parses responses, does not generate them.
"""

import logging
import re
from typing import Any, Optional

from models.question_type import QuestionType, ClassificationResult
from models.analysis_result import Explanation

logger = logging.getLogger(__name__)


class ResponseParser:
    """
    Parses LLM responses into structured formats.
    Handles code extraction, classification parsing, and explanation parsing.
    """

    def parse_code_response(self, response: str) -> str:
        """
        Extract Python code from an LLM response.

        Args:
            response: Raw LLM response.

        Returns:
            Extracted Python code.
        """
        # Try to extract code from markdown code blocks
        code_block_pattern = r"```python\s*(.*?)```"
        matches = re.findall(code_block_pattern, response, re.DOTALL)

        if matches:
            code = matches[0].strip()
            return self._clean_code(code)

        # Try generic code block
        generic_block_pattern = r"```\s*(.*?)```"
        matches = re.findall(generic_block_pattern, response, re.DOTALL)

        if matches:
            code = matches[0].strip()
            return self._clean_code(code)

        # No code block found, assume entire response is code
        # (common when using stop sequences)
        return self._clean_code(response)

    def _clean_code(self, code: str) -> str:
        """
        Clean extracted code.

        Args:
            code: Raw code string.

        Returns:
            Cleaned code string.
        """
        # Remove leading/trailing whitespace
        code = code.strip()

        # Remove common artifacts
        if code.startswith("python"):
            code = code[6:].strip()

        # Remove any trailing markdown
        if code.endswith("```"):
            code = code[:-3].strip()

        # Ensure code ends with a newline
        if code and not code.endswith("\n"):
            code += "\n"

        return code

    def parse_classification_response(self, response: str) -> ClassificationResult:
        """
        Parse a classification response into a ClassificationResult.

        Args:
            response: Raw LLM response.

        Returns:
            Parsed ClassificationResult.
        """
        response = response.strip()

        # Try to parse formatted response: CATEGORY|CONFIDENCE|REASONING
        parts = response.split("|")

        if len(parts) >= 2:
            category_str = parts[0].strip().upper()
            try:
                confidence = float(parts[1].strip())
                confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
            except ValueError:
                confidence = 0.5

            reasoning = parts[2].strip() if len(parts) > 2 else ""
        else:
            # Try to extract from unstructured response
            category_str, confidence, reasoning = self._extract_classification_unstructured(
                response
            )

        # Map to QuestionType
        type_mapping = {
            "DESCRIPTIVE": QuestionType.DESCRIPTIVE,
            "DIAGNOSTIC": QuestionType.DIAGNOSTIC,
            "PREDICTIVE": QuestionType.PREDICTIVE,
            "COMPARATIVE": QuestionType.COMPARATIVE,
            "EXPLORATORY": QuestionType.EXPLORATORY,
            "PRESCRIPTIVE": QuestionType.PRESCRIPTIVE,
        }

        question_type = type_mapping.get(category_str, QuestionType.DESCRIPTIVE)

        return ClassificationResult(
            question_type=question_type,
            confidence=confidence,
            reasoning=reasoning,
        )

    def _extract_classification_unstructured(
        self, response: str
    ) -> tuple[str, float, str]:
        """
        Extract classification from unstructured response.

        Args:
            response: Unstructured LLM response.

        Returns:
            Tuple of (category, confidence, reasoning).
        """
        response_upper = response.upper()

        # Look for category keywords
        categories = [
            "DESCRIPTIVE",
            "DIAGNOSTIC",
            "PREDICTIVE",
            "COMPARATIVE",
            "EXPLORATORY",
            "PRESCRIPTIVE",
        ]

        found_category = "DESCRIPTIVE"
        for category in categories:
            if category in response_upper:
                found_category = category
                break

        # Try to extract confidence
        confidence = 0.5
        confidence_patterns = [
            r"confidence[:\s]+(\d+\.?\d*)",
            r"(\d+\.?\d*)[%\s]*confidence",
            r"(\d+\.?\d*)/1\.0",
        ]

        for pattern in confidence_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                try:
                    conf_val = float(match.group(1))
                    if conf_val > 1:
                        conf_val /= 100  # Convert percentage
                    confidence = max(0.0, min(1.0, conf_val))
                    break
                except ValueError:
                    pass

        return found_category, confidence, response

    def parse_explanation_response(self, response: str) -> Explanation:
        """
        Parse an explanation response into an Explanation object.

        Args:
            response: Raw LLM response.

        Returns:
            Parsed Explanation.
        """
        response = response.strip()

        # Try to parse structured format
        answer = ""
        methodology = ""
        caveats = []
        follow_ups = []

        # Parse ANSWER section
        answer_match = re.search(
            r"ANSWER:\s*(.*?)(?=METHODOLOGY:|CAVEATS:|FOLLOW_UP:|$)",
            response,
            re.DOTALL | re.IGNORECASE,
        )
        if answer_match:
            answer = answer_match.group(1).strip()

        # Parse METHODOLOGY section
        method_match = re.search(
            r"METHODOLOGY:\s*(.*?)(?=CAVEATS:|FOLLOW_UP:|$)",
            response,
            re.DOTALL | re.IGNORECASE,
        )
        if method_match:
            methodology = method_match.group(1).strip()

        # Parse CAVEATS section
        caveat_match = re.search(
            r"CAVEATS:\s*(.*?)(?=FOLLOW_UP:|$)",
            response,
            re.DOTALL | re.IGNORECASE,
        )
        if caveat_match:
            caveat_text = caveat_match.group(1).strip()
            # Split by bullets or newlines
            caveats = [
                c.strip().lstrip("•-*")
                for c in re.split(r"[\n•\-\*]", caveat_text)
                if c.strip()
            ]

        # Parse FOLLOW_UP section
        follow_match = re.search(
            r"FOLLOW_UP:\s*(.*?)$",
            response,
            re.DOTALL | re.IGNORECASE,
        )
        if follow_match:
            follow_text = follow_match.group(1).strip()
            follow_ups = [
                f.strip().lstrip("•-*0123456789.")
                for f in re.split(r"[\n•\-\*]|\d\.", follow_text)
                if f.strip() and "?" in f
            ]

        # If structured parsing failed, use the whole response as answer
        if not answer:
            answer = response
            # Try to extract follow-up questions
            follow_ups = [
                line.strip()
                for line in response.split("\n")
                if line.strip().endswith("?") and len(line.strip()) > 10
            ][-3:]

        return Explanation(
            answer=answer,
            reasoning=methodology,
            caveats=caveats,
            confidence=0.7,  # Default confidence
            follow_up_suggestions=follow_ups[:3],  # Limit to 3
        )

    def parse_entity_extraction_response(self, response: str) -> dict:
        """
        Parse an entity extraction response.

        Args:
            response: Raw LLM response.

        Returns:
            Dictionary of extracted entities.
        """
        entities = {
            "columns": [],
            "operations": [],
            "filters": {},
            "time_period": None,
            "groupings": [],
        }

        # Parse COLUMNS
        col_match = re.search(
            r"COLUMNS:\s*(.*?)(?=OPERATIONS:|FILTERS:|TIME_PERIOD:|GROUPINGS:|$)",
            response,
            re.IGNORECASE,
        )
        if col_match:
            cols_text = col_match.group(1).strip()
            if cols_text.upper() != "NONE":
                entities["columns"] = [c.strip() for c in cols_text.split(",") if c.strip()]

        # Parse OPERATIONS
        op_match = re.search(
            r"OPERATIONS:\s*(.*?)(?=FILTERS:|TIME_PERIOD:|GROUPINGS:|$)",
            response,
            re.IGNORECASE,
        )
        if op_match:
            ops_text = op_match.group(1).strip()
            if ops_text.upper() != "NONE":
                entities["operations"] = [o.strip() for o in ops_text.split(",") if o.strip()]

        # Parse FILTERS
        filter_match = re.search(
            r"FILTERS:\s*(.*?)(?=TIME_PERIOD:|GROUPINGS:|$)",
            response,
            re.IGNORECASE,
        )
        if filter_match:
            filter_text = filter_match.group(1).strip()
            if filter_text.upper() != "NONE":
                # Parse key=value pairs
                for pair in filter_text.split(","):
                    if "=" in pair:
                        key, value = pair.split("=", 1)
                        entities["filters"][key.strip()] = value.strip()

        # Parse TIME_PERIOD
        time_match = re.search(
            r"TIME_PERIOD:\s*(.*?)(?=GROUPINGS:|$)",
            response,
            re.IGNORECASE,
        )
        if time_match:
            time_text = time_match.group(1).strip()
            if time_text.upper() != "NONE":
                entities["time_period"] = time_text

        # Parse GROUPINGS
        group_match = re.search(
            r"GROUPINGS:\s*(.*?)$",
            response,
            re.IGNORECASE,
        )
        if group_match:
            group_text = group_match.group(1).strip()
            if group_text.upper() != "NONE":
                entities["groupings"] = [g.strip() for g in group_text.split(",") if g.strip()]

        return entities

    def parse_follow_up_suggestions(self, response: str) -> list[str]:
        """
        Parse follow-up question suggestions from response.

        Args:
            response: Raw LLM response.

        Returns:
            List of follow-up questions.
        """
        # Split by newlines and filter for questions
        lines = response.strip().split("\n")
        questions = []

        for line in lines:
            line = line.strip()
            # Remove numbering
            line = re.sub(r"^\d+[\.\)]\s*", "", line)
            line = line.lstrip("•-* ")

            if line and "?" in line:
                questions.append(line)

        return questions[:5]  # Limit to 5 suggestions

    def extract_result_value(self, result: Any) -> str:
        """
        Convert a result value to a string representation.

        Args:
            result: Any result value.

        Returns:
            String representation suitable for explanation.
        """
        if result is None:
            return "No result"

        # Handle pandas objects
        if hasattr(result, "to_string"):
            return result.to_string()

        # Handle numpy arrays
        if hasattr(result, "tolist"):
            return str(result.tolist())

        return str(result)
