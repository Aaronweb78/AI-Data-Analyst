"""
Interface for schema extraction operations.
Responsible for extracting metadata about data structure.
"""

from abc import ABC, abstractmethod

import pandas as pd

from models.data_schema import DataSchema


class ISchemaProvider(ABC):
    """
    Interface for extracting schema information from DataFrames.
    Provides metadata about columns, types, and data characteristics.
    """

    @abstractmethod
    def extract_schema(self, df: pd.DataFrame, source_name: str = "") -> DataSchema:
        """
        Extract schema information from a DataFrame.

        Args:
            df: The DataFrame to analyze.
            source_name: Optional name/identifier for the data source.

        Returns:
            DataSchema containing column info, types, samples, and statistics.
        """
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    def detect_column_types(self, df: pd.DataFrame) -> dict[str, str]:
        """
        Detect semantic types for columns (date, numeric, categorical, text).

        Args:
            df: The DataFrame to analyze.

        Returns:
            Dictionary mapping column names to semantic types.
        """
        pass
