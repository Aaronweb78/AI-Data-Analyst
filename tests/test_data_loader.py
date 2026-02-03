"""
Tests for the data loading services.
"""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from config import DataConfig
from services.data.file_validator import FileValidator
from services.data.data_loader import DataLoader
from services.data.schema_extractor import SchemaExtractor


@pytest.fixture
def data_config():
    """Create a test data configuration."""
    return DataConfig(
        max_file_size_mb=10,
        allowed_extensions=[".csv", ".xlsx", ".json", ".sqlite", ".db", ".parquet"],
        sample_rows=5,
    )


@pytest.fixture
def file_validator(data_config):
    """Create a file validator."""
    return FileValidator(data_config)


@pytest.fixture
def data_loader(file_validator, data_config):
    """Create a data loader."""
    return DataLoader(file_validator, data_config)


@pytest.fixture
def schema_extractor(data_config):
    """Create a schema extractor."""
    return SchemaExtractor(data_config)


@pytest.fixture
def sample_csv_file():
    """Create a temporary CSV file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("name,age,salary,department\n")
        f.write("Alice,30,50000,Engineering\n")
        f.write("Bob,25,45000,Marketing\n")
        f.write("Charlie,35,60000,Engineering\n")
        f.write("Diana,28,52000,Sales\n")
        f.write("Eve,32,55000,Marketing\n")
        f.name
    yield f.name
    os.unlink(f.name)


@pytest.fixture
def sample_json_file():
    """Create a temporary JSON file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        data = [
            {"name": "Alice", "age": 30, "salary": 50000},
            {"name": "Bob", "age": 25, "salary": 45000},
        ]
        json.dump(data, f)
    yield f.name
    os.unlink(f.name)


class TestFileValidator:
    """Tests for FileValidator."""

    def test_validate_valid_file(self, file_validator, sample_csv_file):
        """Test validation of a valid file."""
        is_valid, errors = file_validator.validate(sample_csv_file)
        assert is_valid is True
        assert len(errors) == 0

    def test_validate_nonexistent_file(self, file_validator):
        """Test validation of a nonexistent file."""
        is_valid, errors = file_validator.validate("/nonexistent/file.csv")
        assert is_valid is False
        assert len(errors) > 0
        assert "not found" in errors[0].lower()

    def test_validate_unsupported_extension(self, file_validator):
        """Test validation of unsupported file type."""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"test content")
            temp_path = f.name

        try:
            is_valid, errors = file_validator.validate(temp_path)
            assert is_valid is False
            assert any("unsupported" in e.lower() for e in errors)
        finally:
            os.unlink(temp_path)

    def test_get_file_info(self, file_validator, sample_csv_file):
        """Test getting file information."""
        info = file_validator.get_file_info(sample_csv_file)
        assert info["exists"] is True
        assert info["extension"] == ".csv"
        assert info["is_supported"] is True
        assert info["size_bytes"] > 0


class TestDataLoader:
    """Tests for DataLoader."""

    def test_load_csv(self, data_loader, sample_csv_file):
        """Test loading a CSV file."""
        df = data_loader.load(sample_csv_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert list(df.columns) == ["name", "age", "salary", "department"]

    def test_load_json(self, data_loader, sample_json_file):
        """Test loading a JSON file."""
        df = data_loader.load(sample_json_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "name" in df.columns

    def test_can_load(self, data_loader, sample_csv_file):
        """Test checking if loader can handle a file."""
        assert data_loader.can_load(sample_csv_file) is True
        assert data_loader.can_load("file.unsupported") is False

    def test_get_supported_extensions(self, data_loader):
        """Test getting supported extensions."""
        extensions = data_loader.get_supported_extensions()
        assert ".csv" in extensions
        assert ".json" in extensions


class TestSchemaExtractor:
    """Tests for SchemaExtractor."""

    def test_extract_schema(self, schema_extractor, sample_csv_file, data_loader):
        """Test extracting schema from a DataFrame."""
        df = data_loader.load(sample_csv_file)
        schema = schema_extractor.extract_schema(df, "test_data")

        assert schema.source_name == "test_data"
        assert schema.row_count == 5
        assert schema.column_count == 4
        assert len(schema.columns) == 4

    def test_detect_column_types(self, schema_extractor, data_loader, sample_csv_file):
        """Test detecting column types."""
        df = data_loader.load(sample_csv_file)
        types = schema_extractor.detect_column_types(df)

        assert "name" in types
        assert types["age"] == "numeric"
        assert types["salary"] == "numeric"
        assert types["department"] in ["categorical", "text"]

    def test_schema_to_llm_context(self, schema_extractor, data_loader, sample_csv_file):
        """Test generating LLM context from schema."""
        df = data_loader.load(sample_csv_file)
        schema = schema_extractor.extract_schema(df, "test_data")
        context = schema.to_llm_context()

        assert "test_data" in context
        assert "name" in context
        assert "age" in context
        assert "5" in context  # row count


class TestSchemaProperties:
    """Tests for DataSchema model properties."""

    def test_column_categories(self, schema_extractor, data_loader, sample_csv_file):
        """Test schema column categorization."""
        df = data_loader.load(sample_csv_file)
        schema = schema_extractor.extract_schema(df)

        # Should have numeric columns
        assert len(schema.numeric_columns) >= 2  # age, salary
        assert "age" in schema.numeric_columns
        assert "salary" in schema.numeric_columns

    def test_schema_to_dict(self, schema_extractor, data_loader, sample_csv_file):
        """Test converting schema to dictionary."""
        df = data_loader.load(sample_csv_file)
        schema = schema_extractor.extract_schema(df)
        schema_dict = schema.to_dict()

        assert "source_name" in schema_dict
        assert "row_count" in schema_dict
        assert "columns" in schema_dict
        assert isinstance(schema_dict["columns"], list)
