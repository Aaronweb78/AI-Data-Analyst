"""
Tests for the analysis services.
"""

import pytest
import pandas as pd
import numpy as np

from config import DataConfig, SandboxConfig, LLMConfig
from models.analysis_request import AnalysisRequest
from models.question_type import QuestionType
from services.data.schema_extractor import SchemaExtractor
from services.analysis.analyzer_factory import AnalyzerFactory


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=100, freq="D"),
        "product": np.random.choice(["A", "B", "C"], 100),
        "sales": np.random.randint(100, 1000, 100),
        "quantity": np.random.randint(1, 50, 100),
        "price": np.random.uniform(10, 100, 100).round(2),
    })


@pytest.fixture
def schema_extractor():
    """Create a schema extractor."""
    return SchemaExtractor(DataConfig())


@pytest.fixture
def sample_schema(schema_extractor, sample_dataframe):
    """Create a sample schema."""
    return schema_extractor.extract_schema(sample_dataframe, "test_sales")


@pytest.fixture
def analysis_request(sample_dataframe, sample_schema):
    """Create a sample analysis request."""
    return AnalysisRequest(
        question="What is the total sales?",
        data=sample_dataframe,
        schema=sample_schema,
        question_type=QuestionType.DESCRIPTIVE,
    )


class TestAnalysisRequest:
    """Tests for AnalysisRequest model."""

    def test_create_request(self, sample_dataframe, sample_schema):
        """Test creating an analysis request."""
        request = AnalysisRequest(
            question="Test question",
            data=sample_dataframe,
            schema=sample_schema,
        )

        assert request.question == "Test question"
        assert request.row_count == 100
        assert request.column_count == 5

    def test_request_with_question_type(self, sample_dataframe, sample_schema):
        """Test setting question type."""
        request = AnalysisRequest(
            question="Test question",
            data=sample_dataframe,
            schema=sample_schema,
            question_type=QuestionType.DESCRIPTIVE,
        )

        new_request = request.with_question_type(QuestionType.PREDICTIVE)
        assert new_request.question_type == QuestionType.PREDICTIVE
        assert new_request.request_id == request.request_id

    def test_request_validation(self, sample_dataframe, sample_schema):
        """Test request validation."""
        with pytest.raises(ValueError):
            AnalysisRequest(
                question="",  # Empty question should fail
                data=sample_dataframe,
                schema=sample_schema,
            )

    def test_request_to_dict(self, analysis_request):
        """Test converting request to dictionary."""
        result = analysis_request.to_dict()

        assert "request_id" in result
        assert "question" in result
        assert "row_count" in result
        assert result["question"] == "What is the total sales?"


class TestQuestionType:
    """Tests for QuestionType enum."""

    def test_from_string(self):
        """Test creating QuestionType from string."""
        assert QuestionType.from_string("descriptive") == QuestionType.DESCRIPTIVE
        assert QuestionType.from_string("PREDICTIVE") == QuestionType.PREDICTIVE

    def test_from_string_invalid(self):
        """Test invalid string raises error."""
        with pytest.raises(ValueError):
            QuestionType.from_string("invalid_type")

    def test_get_description(self):
        """Test getting question type description."""
        desc = QuestionType.DESCRIPTIVE.get_description()
        assert "what happened" in desc.lower()


class TestAnalyzerFactory:
    """Tests for AnalyzerFactory."""

    def test_register_analyzer(self):
        """Test registering an analyzer."""
        # Create a mock analyzer
        class MockAnalyzer:
            def can_handle(self, request):
                return request.question_type == QuestionType.DESCRIPTIVE

            def get_supported_question_types(self):
                return [QuestionType.DESCRIPTIVE]

            def get_analyzer_name(self):
                return "Mock Analyzer"

            def get_capabilities(self):
                return ["Testing"]

        factory = AnalyzerFactory([])
        factory.register_analyzer(MockAnalyzer())

        assert len(factory.get_all_analyzers()) == 1

    def test_get_analyzer_info(self):
        """Test getting analyzer information."""
        class MockAnalyzer:
            def can_handle(self, request):
                return True

            def get_supported_question_types(self):
                return [QuestionType.DESCRIPTIVE]

            def get_analyzer_name(self):
                return "Mock"

            def get_capabilities(self):
                return ["Cap1", "Cap2"]

        factory = AnalyzerFactory([MockAnalyzer()])
        info = factory.get_analyzer_info()

        assert len(info) == 1
        assert info[0]["name"] == "Mock"
        assert "descriptive" in info[0]["supported_types"]


class TestDataSchema:
    """Tests for DataSchema model."""

    def test_numeric_columns(self, sample_schema):
        """Test getting numeric columns."""
        numeric = sample_schema.numeric_columns
        assert "sales" in numeric
        assert "quantity" in numeric
        assert "price" in numeric

    def test_datetime_columns(self, sample_schema):
        """Test getting datetime columns."""
        datetime_cols = sample_schema.datetime_columns
        assert "date" in datetime_cols

    def test_categorical_columns(self, sample_schema):
        """Test getting categorical columns."""
        cat_cols = sample_schema.categorical_columns
        assert "product" in cat_cols

    def test_get_column(self, sample_schema):
        """Test getting a specific column."""
        col = sample_schema.get_column("sales")
        assert col is not None
        assert col.name == "sales"
        assert col.is_numeric

    def test_get_nonexistent_column(self, sample_schema):
        """Test getting a nonexistent column returns None."""
        col = sample_schema.get_column("nonexistent")
        assert col is None
