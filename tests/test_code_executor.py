"""
Tests for the code execution services.
"""

import pytest
import pandas as pd
import numpy as np

from config import SandboxConfig
from services.execution.sandbox import Sandbox
from services.execution.code_executor import CodeExecutor
from services.execution.result_formatter import ResultFormatter


@pytest.fixture
def sandbox_config():
    """Create a sandbox configuration for testing."""
    return SandboxConfig(
        max_execution_time=5,
        max_memory_mb=256,
    )


@pytest.fixture
def sandbox(sandbox_config):
    """Create a sandbox."""
    return Sandbox(sandbox_config)


@pytest.fixture
def code_executor(sandbox):
    """Create a code executor."""
    return CodeExecutor(sandbox)


@pytest.fixture
def result_formatter():
    """Create a result formatter."""
    return ResultFormatter()


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for testing."""
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "age": [25, 30, 35],
        "salary": [50000, 60000, 70000],
    })


class TestSandbox:
    """Tests for Sandbox."""

    def test_validate_safe_code(self, sandbox):
        """Test validation of safe code."""
        code = """
result = df['age'].mean()
"""
        is_valid, errors = sandbox.validate_code(code)
        assert is_valid is True
        assert len(errors) == 0

    def test_validate_blocked_import(self, sandbox):
        """Test blocking of dangerous imports."""
        code = """
import os
result = os.listdir('/')
"""
        is_valid, errors = sandbox.validate_code(code)
        assert is_valid is False
        assert any("import" in e.lower() for e in errors)

    def test_validate_blocked_eval(self, sandbox):
        """Test blocking of eval."""
        code = """
result = eval('1 + 1')
"""
        is_valid, errors = sandbox.validate_code(code)
        assert is_valid is False

    def test_validate_blocked_exec(self, sandbox):
        """Test blocking of exec."""
        code = """
exec('print("hello")')
result = None
"""
        is_valid, errors = sandbox.validate_code(code)
        assert is_valid is False

    def test_validate_blocked_open(self, sandbox):
        """Test blocking of open."""
        code = """
with open('/etc/passwd', 'r') as f:
    result = f.read()
"""
        is_valid, errors = sandbox.validate_code(code)
        assert is_valid is False

    def test_get_safe_globals(self, sandbox, sample_dataframe):
        """Test getting safe globals."""
        context = {"df": sample_dataframe}
        globals_dict = sandbox.get_safe_globals(context)

        assert "df" in globals_dict
        assert "pd" in globals_dict
        assert "np" in globals_dict
        assert "pandas" in globals_dict

    def test_allowed_modules(self, sandbox):
        """Test allowed modules list."""
        modules = sandbox.allowed_modules
        assert "pandas" in modules
        assert "numpy" in modules
        assert "math" in modules


class TestCodeExecutor:
    """Tests for CodeExecutor."""

    def test_execute_simple_code(self, code_executor, sample_dataframe):
        """Test executing simple code."""
        code = "result = df['age'].mean()"
        context = {"df": sample_dataframe}

        result = code_executor.execute(code, context)

        assert result.success is True
        assert result.output == 30.0

    def test_execute_pandas_operations(self, code_executor, sample_dataframe):
        """Test executing pandas operations."""
        code = """
result = df.groupby('name')['salary'].sum().to_dict()
"""
        context = {"df": sample_dataframe}

        result = code_executor.execute(code, context)

        assert result.success is True
        assert result.output == {"Alice": 50000, "Bob": 60000, "Charlie": 70000}

    def test_execute_invalid_code(self, code_executor, sample_dataframe):
        """Test executing code with syntax error."""
        code = "result = df['age'."  # Syntax error
        context = {"df": sample_dataframe}

        result = code_executor.execute(code, context)

        assert result.success is False
        assert "Syntax" in result.error_type or "Syntax" in result.error_message

    def test_execute_runtime_error(self, code_executor, sample_dataframe):
        """Test executing code that raises runtime error."""
        code = "result = df['nonexistent_column'].sum()"
        context = {"df": sample_dataframe}

        result = code_executor.execute(code, context)

        assert result.success is False
        assert result.error_type == "KeyError"

    def test_execute_blocked_code(self, code_executor, sample_dataframe):
        """Test executing blocked code."""
        code = """
import os
result = os.getcwd()
"""
        context = {"df": sample_dataframe}

        result = code_executor.execute(code, context)

        assert result.success is False
        assert "validation" in result.error_type.lower() or "blocked" in result.error_message.lower()

    def test_validate_code(self, code_executor):
        """Test code validation."""
        safe_code = "result = 1 + 1"
        is_valid, errors = code_executor.validate_code(safe_code)
        assert is_valid is True

        unsafe_code = "import sys; result = sys.version"
        is_valid, errors = code_executor.validate_code(unsafe_code)
        assert is_valid is False


class TestResultFormatter:
    """Tests for ResultFormatter."""

    def test_format_scalar(self, result_formatter):
        """Test formatting scalar values."""
        result = result_formatter.format_result(42)
        assert result["type"] == "int"
        assert result["value"] == 42

        result = result_formatter.format_result(3.14)
        assert result["type"] == "float"
        assert result["value"] == 3.14

    def test_format_dataframe(self, result_formatter, sample_dataframe):
        """Test formatting DataFrame."""
        result = result_formatter.format_result(sample_dataframe)

        assert result["type"] == "dataframe"
        assert result["value"]["shape"]["rows"] == 3
        assert result["value"]["shape"]["cols"] == 3
        assert len(result["value"]["columns"]) == 3

    def test_format_series(self, result_formatter, sample_dataframe):
        """Test formatting Series."""
        series = sample_dataframe["age"]
        result = result_formatter.format_result(series)

        assert result["type"] == "series"
        assert result["value"]["length"] == 3

    def test_format_dict(self, result_formatter):
        """Test formatting dictionary."""
        data = {"a": 1, "b": 2}
        result = result_formatter.format_result(data)

        assert result["type"] == "dict"
        assert result["value"] == {"a": 1, "b": 2}

    def test_format_none(self, result_formatter):
        """Test formatting None."""
        result = result_formatter.format_result(None)

        assert result["type"] == "null"
        assert result["value"] is None

    def test_format_for_explanation(self, result_formatter, sample_dataframe):
        """Test formatting for LLM explanation."""
        # Scalar
        text = result_formatter.format_for_explanation(42)
        assert "42" in text

        # DataFrame
        text = result_formatter.format_for_explanation(sample_dataframe)
        assert "Alice" in text

    def test_suggest_visualization(self, result_formatter, sample_dataframe):
        """Test visualization suggestion."""
        # Series should suggest bar chart
        series = sample_dataframe.set_index("name")["salary"]
        viz = result_formatter.suggest_visualization(series)

        assert viz is not None
        assert viz.chart_type in ["bar", "line"]
