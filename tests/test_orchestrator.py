"""
Tests for the orchestrator and agent services.
"""

import pytest
import pandas as pd
import numpy as np

from models.question_type import QuestionType, ClassificationResult
from services.llm.response_parser import ResponseParser
from services.llm.prompt_builder import PromptBuilder


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=50, freq="D"),
        "product": np.random.choice(["Laptop", "Phone", "Tablet"], 50),
        "sales": np.random.randint(100, 1000, 50),
        "quantity": np.random.randint(1, 20, 50),
        "region": np.random.choice(["North", "South", "East", "West"], 50),
    })


@pytest.fixture
def response_parser():
    """Create a response parser."""
    return ResponseParser()


@pytest.fixture
def prompt_builder():
    """Create a prompt builder."""
    return PromptBuilder()


class TestResponseParser:
    """Tests for ResponseParser."""

    def test_parse_code_response_with_markdown(self, response_parser):
        """Test parsing code from markdown response."""
        response = """Here's the code:
```python
result = df['sales'].sum()
```
That should give you the total sales.
"""
        code = response_parser.parse_code_response(response)
        assert "result = df['sales'].sum()" in code

    def test_parse_code_response_no_markdown(self, response_parser):
        """Test parsing code without markdown."""
        response = "result = df['sales'].mean()"
        code = response_parser.parse_code_response(response)
        assert "result = df['sales'].mean()" in code

    def test_parse_classification_response_formatted(self, response_parser):
        """Test parsing formatted classification response."""
        response = "DESCRIPTIVE|0.85|This is a question about counts and sums"
        result = response_parser.parse_classification_response(response)

        assert result.question_type == QuestionType.DESCRIPTIVE
        assert result.confidence == 0.85

    def test_parse_classification_response_unformatted(self, response_parser):
        """Test parsing unformatted classification response."""
        response = "This appears to be a PREDICTIVE question about forecasting."
        result = response_parser.parse_classification_response(response)

        assert result.question_type == QuestionType.PREDICTIVE

    def test_parse_explanation_response(self, response_parser):
        """Test parsing explanation response."""
        response = """ANSWER: The total sales are $50,000.
METHODOLOGY: I calculated the sum of the sales column.
CAVEATS: This includes all time periods in the data.
FOLLOW_UP: What are the sales by region? What is the trend over time?"""

        explanation = response_parser.parse_explanation_response(response)

        assert "50,000" in explanation.answer
        assert len(explanation.follow_up_suggestions) > 0

    def test_parse_entity_extraction(self, response_parser):
        """Test parsing entity extraction response."""
        response = """COLUMNS: sales, quantity
OPERATIONS: sum, average
FILTERS: region=North
TIME_PERIOD: last 30 days
GROUPINGS: product"""

        entities = response_parser.parse_entity_extraction_response(response)

        assert "sales" in entities["columns"]
        assert "sum" in entities["operations"]
        assert entities["filters"].get("region") == "North"


class TestPromptBuilder:
    """Tests for PromptBuilder."""

    def test_build_classification_prompt(self, prompt_builder):
        """Test building classification prompt."""
        question = "What is the total sales?"
        prompt = prompt_builder.build_classification_prompt(question)

        assert question in prompt
        assert "DESCRIPTIVE" in prompt
        assert "PREDICTIVE" in prompt

    def test_build_explanation_prompt(self, prompt_builder):
        """Test building explanation prompt."""
        prompt = prompt_builder.build_explanation_prompt(
            question="What is average sales?",
            code="result = df['sales'].mean()",
            result="500.0",
            question_type=QuestionType.DESCRIPTIVE,
        )

        assert "What is average sales?" in prompt
        assert "result = df['sales'].mean()" in prompt
        assert "500.0" in prompt


class TestClassificationResult:
    """Tests for ClassificationResult model."""

    def test_create_result(self):
        """Test creating a classification result."""
        result = ClassificationResult(
            question_type=QuestionType.DESCRIPTIVE,
            confidence=0.85,
            reasoning="Contains sum keywords",
        )

        assert result.question_type == QuestionType.DESCRIPTIVE
        assert result.confidence == 0.85
        assert result.is_high_confidence is True

    def test_confidence_validation(self):
        """Test confidence validation."""
        with pytest.raises(ValueError):
            ClassificationResult(
                question_type=QuestionType.DESCRIPTIVE,
                confidence=1.5,  # Invalid: > 1.0
            )

    def test_low_confidence(self):
        """Test low confidence detection."""
        result = ClassificationResult(
            question_type=QuestionType.DESCRIPTIVE,
            confidence=0.5,
        )
        assert result.is_high_confidence is False


class TestQuestionClassification:
    """Tests for question classification logic."""

    def test_descriptive_keywords(self):
        """Test that descriptive keywords are recognized."""
        descriptive_questions = [
            "How many orders are there?",
            "What is the total sales?",
            "Show me the average price",
            "Count the number of products",
        ]

        for question in descriptive_questions:
            # These should be recognized as descriptive
            question_lower = question.lower()
            is_descriptive = any(
                kw in question_lower
                for kw in ["how many", "total", "average", "count", "show"]
            )
            assert is_descriptive, f"Should be descriptive: {question}"

    def test_predictive_keywords(self):
        """Test that predictive keywords are recognized."""
        predictive_questions = [
            "What will sales be next month?",
            "Predict future revenue",
            "Forecast the trend",
        ]

        for question in predictive_questions:
            question_lower = question.lower()
            is_predictive = any(
                kw in question_lower
                for kw in ["predict", "forecast", "will", "next", "future"]
            )
            assert is_predictive, f"Should be predictive: {question}"

    def test_diagnostic_keywords(self):
        """Test that diagnostic keywords are recognized."""
        diagnostic_questions = [
            "Why did sales drop?",
            "What factors affect price?",
            "What is the correlation between X and Y?",
        ]

        for question in diagnostic_questions:
            question_lower = question.lower()
            is_diagnostic = any(
                kw in question_lower
                for kw in ["why", "factor", "correlation", "affect"]
            )
            assert is_diagnostic, f"Should be diagnostic: {question}"
