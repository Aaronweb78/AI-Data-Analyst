"""
Interface for data loading operations.
Responsible for loading data from various file formats into DataFrames.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

import pandas as pd


class IDataLoader(ABC):
    """
    Interface for data loading operations.
    Implementations handle different file formats (CSV, XLSX, SQLite, JSON, Parquet).
    """

    @abstractmethod
    def load(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load data from a file into a pandas DataFrame.

        Args:
            file_path: Path to the data file.

        Returns:
            DataFrame containing the loaded data.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is not supported.
            DataLoadError: If there's an error loading the data.
        """
        pass

    @abstractmethod
    def get_supported_extensions(self) -> list[str]:
        """
        Get list of supported file extensions.

        Returns:
            List of supported file extensions (e.g., ['.csv', '.xlsx']).
        """
        pass

    @abstractmethod
    def can_load(self, file_path: Union[str, Path]) -> bool:
        """
        Check if this loader can handle the given file.

        Args:
            file_path: Path to the data file.

        Returns:
            True if the file can be loaded, False otherwise.
        """
        pass
