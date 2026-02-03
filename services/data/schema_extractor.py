"""
Schema extraction service.
Extracts metadata about dataset structure and content.
Single Responsibility: Only extracts schema, does not load or transform data.
"""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from config import DataConfig
from interfaces.i_schema_provider import ISchemaProvider
from models.data_schema import DataSchema, ColumnInfo

logger = logging.getLogger(__name__)


class SchemaExtractor(ISchemaProvider):
    """
    Extracts schema information from pandas DataFrames.
    Provides metadata about columns, types, and data characteristics.
    """

    def __init__(self, config: DataConfig) -> None:
        """
        Initialize the schema extractor.

        Args:
            config: Data configuration.
        """
        self._sample_rows = config.sample_rows
        self._max_unique_display = config.max_unique_values_display

    def extract_schema(self, df: pd.DataFrame, source_name: str = "") -> DataSchema:
        """
        Extract schema information from a DataFrame.

        Args:
            df: The DataFrame to analyze.
            source_name: Optional name/identifier for the data source.

        Returns:
            DataSchema containing column info, types, samples, and statistics.
        """
        logger.info(f"Extracting schema for dataset: {source_name}")

        columns = []
        for col_name in df.columns:
            col_info = self._extract_column_info(df, col_name)
            columns.append(col_info)

        schema = DataSchema(
            source_name=source_name or "unknown",
            row_count=len(df),
            column_count=len(df.columns),
            columns=columns,
            memory_usage_bytes=int(df.memory_usage(deep=True).sum()),
        )

        logger.info(
            f"Schema extracted: {schema.row_count} rows, {schema.column_count} columns"
        )
        return schema

    def _extract_column_info(self, df: pd.DataFrame, column_name: str) -> ColumnInfo:
        """
        Extract information for a single column.

        Args:
            df: The DataFrame containing the column.
            column_name: Name of the column to analyze.

        Returns:
            ColumnInfo with column metadata.
        """
        series = df[column_name]

        # Basic info
        dtype = str(series.dtype)
        null_count = int(series.isna().sum())
        null_percentage = (null_count / len(df) * 100) if len(df) > 0 else 0.0
        unique_count = int(series.nunique())

        # Determine semantic type
        semantic_type = self._detect_semantic_type(series)

        # Get sample values (non-null)
        sample_values = self._get_sample_values(series)

        # Get statistics based on type
        statistics = self._get_statistics(series, semantic_type)

        return ColumnInfo(
            name=column_name,
            dtype=dtype,
            semantic_type=semantic_type,
            nullable=null_count > 0,
            null_count=null_count,
            null_percentage=null_percentage,
            unique_count=unique_count,
            sample_values=sample_values,
            statistics=statistics,
        )

    def _detect_semantic_type(self, series: pd.Series) -> str:
        """
        Detect the semantic type of a column.

        Args:
            series: The pandas Series to analyze.

        Returns:
            Semantic type string: 'numeric', 'datetime', 'categorical', 'text', 'boolean'.
        """
        dtype = series.dtype

        # Boolean
        if pd.api.types.is_bool_dtype(dtype):
            return "boolean"

        # Datetime
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "datetime"

        # Try to detect datetime from object type
        if dtype == object:
            if self._is_likely_datetime(series):
                return "datetime"

        # Numeric
        if pd.api.types.is_numeric_dtype(dtype):
            return "numeric"

        # Categorical (low cardinality)
        if dtype == object or pd.api.types.is_categorical_dtype(dtype):
            unique_ratio = series.nunique() / len(series) if len(series) > 0 else 1.0
            if unique_ratio < 0.05 or series.nunique() <= 50:
                return "categorical"
            return "text"

        return "text"

    def _is_likely_datetime(self, series: pd.Series) -> bool:
        """
        Check if a series likely contains datetime values.

        Args:
            series: The pandas Series to check.

        Returns:
            True if the series likely contains dates.
        """
        # Sample non-null values
        sample = series.dropna().head(10)
        if len(sample) == 0:
            return False

        # Try to parse as dates
        try:
            pd.to_datetime(sample, errors="raise")
            return True
        except (ValueError, TypeError):
            return False

    def _get_sample_values(self, series: pd.Series) -> list[Any]:
        """
        Get sample values from a series.

        Args:
            series: The pandas Series to sample.

        Returns:
            List of sample values (converted to Python types).
        """
        # Get non-null values
        non_null = series.dropna()
        if len(non_null) == 0:
            return []

        # Sample unique values if possible
        unique_values = non_null.unique()
        n_samples = min(self._sample_rows, len(unique_values))

        samples = []
        for val in unique_values[:n_samples]:
            samples.append(self._convert_to_python_type(val))

        return samples

    def _convert_to_python_type(self, value: Any) -> Any:
        """
        Convert numpy/pandas types to Python native types.

        Args:
            value: Value to convert.

        Returns:
            Python native type.
        """
        if pd.isna(value):
            return None
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return str(value)
        return str(value)

    def _get_statistics(self, series: pd.Series, semantic_type: str) -> dict:
        """
        Get statistics for a series based on its semantic type.

        Args:
            series: The pandas Series to analyze.
            semantic_type: The semantic type of the series.

        Returns:
            Dictionary of statistics.
        """
        stats = {}

        if semantic_type == "numeric":
            stats = self._get_numeric_statistics(series)
        elif semantic_type == "datetime":
            stats = self._get_datetime_statistics(series)
        elif semantic_type == "categorical":
            stats = self._get_categorical_statistics(series)
        elif semantic_type == "text":
            stats = self._get_text_statistics(series)
        elif semantic_type == "boolean":
            stats = self._get_boolean_statistics(series)

        return stats

    def _get_numeric_statistics(self, series: pd.Series) -> dict:
        """Get statistics for numeric columns."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return {}

        return {
            "min": float(non_null.min()),
            "max": float(non_null.max()),
            "mean": float(non_null.mean()),
            "median": float(non_null.median()),
            "std": float(non_null.std()) if len(non_null) > 1 else 0.0,
            "sum": float(non_null.sum()),
            "q25": float(non_null.quantile(0.25)),
            "q75": float(non_null.quantile(0.75)),
        }

    def _get_datetime_statistics(self, series: pd.Series) -> dict:
        """Get statistics for datetime columns."""
        try:
            # Try to convert to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(series):
                series = pd.to_datetime(series, errors="coerce")

            non_null = series.dropna()
            if len(non_null) == 0:
                return {}

            return {
                "min": str(non_null.min()),
                "max": str(non_null.max()),
                "range_days": (non_null.max() - non_null.min()).days,
            }
        except Exception:
            return {}

    def _get_categorical_statistics(self, series: pd.Series) -> dict:
        """Get statistics for categorical columns."""
        value_counts = series.value_counts()
        top_values = value_counts.head(self._max_unique_display)

        return {
            "top_values": {
                str(k): int(v) for k, v in top_values.items()
            },
            "mode": str(value_counts.index[0]) if len(value_counts) > 0 else None,
            "mode_count": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
        }

    def _get_text_statistics(self, series: pd.Series) -> dict:
        """Get statistics for text columns."""
        non_null = series.dropna().astype(str)
        if len(non_null) == 0:
            return {}

        lengths = non_null.str.len()
        return {
            "avg_length": float(lengths.mean()),
            "min_length": int(lengths.min()),
            "max_length": int(lengths.max()),
        }

    def _get_boolean_statistics(self, series: pd.Series) -> dict:
        """Get statistics for boolean columns."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return {}

        true_count = int(non_null.sum())
        false_count = len(non_null) - true_count

        return {
            "true_count": true_count,
            "false_count": false_count,
            "true_percentage": round(true_count / len(non_null) * 100, 2),
        }

    def get_column_summary(self, df: pd.DataFrame, column_name: str) -> dict:
        """
        Get detailed summary for a specific column.

        Args:
            df: The DataFrame containing the column.
            column_name: Name of the column to summarize.

        Returns:
            Dictionary with detailed column statistics and metadata.

        Raises:
            KeyError: If the column does not exist.
        """
        if column_name not in df.columns:
            raise KeyError(f"Column '{column_name}' not found in DataFrame")

        col_info = self._extract_column_info(df, column_name)
        return col_info.to_dict()

    def detect_column_types(self, df: pd.DataFrame) -> dict[str, str]:
        """
        Detect semantic types for all columns.

        Args:
            df: The DataFrame to analyze.

        Returns:
            Dictionary mapping column names to semantic types.
        """
        return {
            col: self._detect_semantic_type(df[col])
            for col in df.columns
        }
