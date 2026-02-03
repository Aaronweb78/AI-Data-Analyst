"""
Result formatter service.
Formats execution results for display and API responses.
Single Responsibility: Only formats results, does not execute code.
"""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from models.analysis_result import ExecutionResult, Visualization

logger = logging.getLogger(__name__)


class ResultFormatter:
    """
    Formats execution results into presentable formats.
    Handles DataFrames, Series, scalars, and complex objects.
    """

    def __init__(self, max_rows: int = 100, max_cols: int = 20) -> None:
        """
        Initialize the result formatter.

        Args:
            max_rows: Maximum rows to include in formatted output.
            max_cols: Maximum columns to include in formatted output.
        """
        self._max_rows = max_rows
        self._max_cols = max_cols

    def format_result(self, result: Any) -> dict:
        """
        Format any result into a serializable dictionary.

        Args:
            result: The result to format.

        Returns:
            Dictionary with formatted result data.
        """
        if result is None:
            return {"type": "null", "value": None}

        if isinstance(result, pd.DataFrame):
            return self._format_dataframe(result)

        if isinstance(result, pd.Series):
            return self._format_series(result)

        if isinstance(result, np.ndarray):
            return self._format_ndarray(result)

        if isinstance(result, (np.integer, np.floating)):
            return self._format_numpy_scalar(result)

        if isinstance(result, (int, float, str, bool)):
            return self._format_scalar(result)

        if isinstance(result, (list, tuple)):
            return self._format_sequence(result)

        if isinstance(result, dict):
            return self._format_dict(result)

        # Fallback: convert to string
        return {"type": "string", "value": str(result)}

    def _format_dataframe(self, df: pd.DataFrame) -> dict:
        """Format a pandas DataFrame."""
        truncated = len(df) > self._max_rows or len(df.columns) > self._max_cols
        display_df = df.head(self._max_rows).iloc[:, : self._max_cols]

        # Convert to records format for JSON serialization
        records = display_df.to_dict(orient="records")

        # Convert any numpy types to Python types
        records = self._convert_numpy_types(records)

        return {
            "type": "dataframe",
            "value": {
                "columns": list(display_df.columns),
                "data": records,
                "shape": {"rows": len(df), "cols": len(df.columns)},
                "truncated": truncated,
            },
            "display": display_df.to_string(max_rows=20),
        }

    def _format_series(self, series: pd.Series) -> dict:
        """Format a pandas Series."""
        truncated = len(series) > self._max_rows
        display_series = series.head(self._max_rows)

        # Convert to dict
        data = display_series.to_dict()
        data = self._convert_numpy_types(data)

        return {
            "type": "series",
            "value": {
                "name": series.name,
                "data": data,
                "length": len(series),
                "truncated": truncated,
            },
            "display": display_series.to_string(),
        }

    def _format_ndarray(self, arr: np.ndarray) -> dict:
        """Format a numpy array."""
        truncated = arr.size > self._max_rows * self._max_cols

        if truncated:
            flat = arr.flatten()[: self._max_rows * self._max_cols]
            data = flat.tolist()
        else:
            data = arr.tolist()

        return {
            "type": "ndarray",
            "value": {
                "data": data,
                "shape": arr.shape,
                "dtype": str(arr.dtype),
                "truncated": truncated,
            },
            "display": str(arr),
        }

    def _format_numpy_scalar(self, value: Any) -> dict:
        """Format a numpy scalar."""
        python_value = value.item()
        return {
            "type": "number",
            "value": python_value,
            "display": str(python_value),
        }

    def _format_scalar(self, value: Any) -> dict:
        """Format a Python scalar."""
        type_name = type(value).__name__
        return {
            "type": type_name,
            "value": value,
            "display": str(value),
        }

    def _format_sequence(self, seq: Any) -> dict:
        """Format a list or tuple."""
        truncated = len(seq) > self._max_rows

        if truncated:
            data = list(seq[: self._max_rows])
        else:
            data = list(seq)

        data = self._convert_numpy_types(data)

        return {
            "type": "list",
            "value": {
                "data": data,
                "length": len(seq),
                "truncated": truncated,
            },
            "display": str(seq),
        }

    def _format_dict(self, d: dict) -> dict:
        """Format a dictionary."""
        d = self._convert_numpy_types(d)

        return {
            "type": "dict",
            "value": d,
            "display": str(d),
        }

    def _convert_numpy_types(self, obj: Any) -> Any:
        """
        Recursively convert numpy types to Python types.

        Args:
            obj: Object to convert.

        Returns:
            Object with numpy types converted to Python types.
        """
        if isinstance(obj, dict):
            return {
                self._convert_numpy_types(k): self._convert_numpy_types(v)
                for k, v in obj.items()
            }
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_numpy_types(item) for item in obj)
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        elif isinstance(obj, (pd.Timestamp, np.datetime64)):
            return str(obj)
        return obj

    def format_for_explanation(self, result: Any) -> str:
        """
        Format result as a string suitable for LLM explanation.

        Args:
            result: The result to format.

        Returns:
            String representation of the result.
        """
        if result is None:
            return "No result"

        if isinstance(result, pd.DataFrame):
            if len(result) <= 10:
                return result.to_string()
            return (
                f"DataFrame with {len(result)} rows and {len(result.columns)} columns.\n"
                f"First 5 rows:\n{result.head().to_string()}\n"
                f"Last 5 rows:\n{result.tail().to_string()}"
            )

        if isinstance(result, pd.Series):
            if len(result) <= 20:
                return result.to_string()
            return (
                f"Series with {len(result)} values.\n"
                f"First 10:\n{result.head(10).to_string()}"
            )

        if isinstance(result, (int, float)):
            if isinstance(result, float):
                return f"{result:,.4f}"
            return f"{result:,}"

        return str(result)

    def suggest_visualization(
        self,
        result: Any,
        question_type: str = "",
    ) -> Optional[Visualization]:
        """
        Suggest an appropriate visualization for the result.

        Args:
            result: The analysis result.
            question_type: Type of question asked.

        Returns:
            Visualization specification, or None if no visualization suggested.
        """
        if result is None:
            return None

        # DataFrame visualizations
        if isinstance(result, pd.DataFrame):
            if len(result.columns) == 2:
                # Two columns - could be bar or line chart
                col1, col2 = result.columns
                if pd.api.types.is_numeric_dtype(result[col2]):
                    if len(result) <= 20:
                        return self._create_bar_chart(result, col1, col2)
                    return self._create_line_chart(result, col1, col2)

            # Multiple numeric columns - possible multi-series chart
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 1 and len(result) <= 50:
                return self._create_multi_bar_chart(result)

        # Series visualization
        if isinstance(result, pd.Series):
            if len(result) <= 20:
                return self._create_bar_chart_from_series(result)
            elif len(result) <= 100:
                return self._create_line_chart_from_series(result)

        return None

    def _create_bar_chart(
        self, df: pd.DataFrame, label_col: str, value_col: str
    ) -> Visualization:
        """Create a bar chart specification."""
        labels = df[label_col].astype(str).tolist()
        values = self._convert_numpy_types(df[value_col].tolist())

        return Visualization(
            chart_type="bar",
            title=f"{value_col} by {label_col}",
            data={
                "labels": labels,
                "datasets": [
                    {
                        "label": value_col,
                        "data": values,
                    }
                ],
            },
        )

    def _create_line_chart(
        self, df: pd.DataFrame, label_col: str, value_col: str
    ) -> Visualization:
        """Create a line chart specification."""
        labels = df[label_col].astype(str).tolist()
        values = self._convert_numpy_types(df[value_col].tolist())

        return Visualization(
            chart_type="line",
            title=f"{value_col} over {label_col}",
            data={
                "labels": labels,
                "datasets": [
                    {
                        "label": value_col,
                        "data": values,
                    }
                ],
            },
        )

    def _create_multi_bar_chart(self, df: pd.DataFrame) -> Visualization:
        """Create a multi-series bar chart."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Use index as labels
        labels = [str(x) for x in df.index.tolist()]

        datasets = []
        for col in numeric_cols[:5]:  # Limit to 5 series
            datasets.append({
                "label": col,
                "data": self._convert_numpy_types(df[col].tolist()),
            })

        return Visualization(
            chart_type="bar",
            title="Comparison",
            data={
                "labels": labels,
                "datasets": datasets,
            },
        )

    def _create_bar_chart_from_series(self, series: pd.Series) -> Visualization:
        """Create a bar chart from a Series."""
        labels = [str(x) for x in series.index.tolist()]
        values = self._convert_numpy_types(series.tolist())

        return Visualization(
            chart_type="bar",
            title=series.name or "Values",
            data={
                "labels": labels,
                "datasets": [
                    {
                        "label": series.name or "Value",
                        "data": values,
                    }
                ],
            },
        )

    def _create_line_chart_from_series(self, series: pd.Series) -> Visualization:
        """Create a line chart from a Series."""
        labels = [str(x) for x in series.index.tolist()]
        values = self._convert_numpy_types(series.tolist())

        return Visualization(
            chart_type="line",
            title=series.name or "Trend",
            data={
                "labels": labels,
                "datasets": [
                    {
                        "label": series.name or "Value",
                        "data": values,
                    }
                ],
            },
        )
