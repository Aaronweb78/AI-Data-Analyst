"""
Data loading service.
Loads data from various file formats into pandas DataFrames.
Single Responsibility: Only loads data, does not validate or transform.
"""

import json
import logging
import sqlite3
from pathlib import Path
from typing import Union, Optional

import pandas as pd

from config import DataConfig
from exceptions import DataLoadError, UnsupportedFileTypeError
from interfaces.i_data_loader import IDataLoader
from services.data.file_validator import FileValidator

logger = logging.getLogger(__name__)


class DataLoader(IDataLoader):
    """
    Loads data from various file formats.
    Supports CSV, XLSX, XLS, SQLite, JSON, and Parquet.
    """

    def __init__(self, file_validator: FileValidator, config: DataConfig) -> None:
        """
        Initialize the data loader.

        Args:
            file_validator: Validator for checking files before loading.
            config: Data configuration.
        """
        self._file_validator = file_validator
        self._config = config

        # Map extensions to loader methods
        self._loaders = {
            ".csv": self._load_csv,
            ".xlsx": self._load_excel,
            ".xls": self._load_excel,
            ".sqlite": self._load_sqlite,
            ".db": self._load_sqlite,
            ".json": self._load_json,
            ".parquet": self._load_parquet,
        }

    def load(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load data from a file into a pandas DataFrame.

        Args:
            file_path: Path to the data file.

        Returns:
            DataFrame containing the loaded data.

        Raises:
            FileNotFoundError: If the file does not exist.
            UnsupportedFileTypeError: If the file format is not supported.
            DataLoadError: If there's an error loading the data.
        """
        file_path = Path(file_path)

        # Validate file first
        self._file_validator.validate_or_raise(file_path)

        extension = file_path.suffix.lower()
        loader = self._loaders.get(extension)

        if loader is None:
            raise UnsupportedFileTypeError(extension, self.get_supported_extensions())

        logger.info(f"Loading data from {file_path} (type: {extension})")

        try:
            df = loader(file_path)
            logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            raise DataLoadError(f"Failed to load {file_path}: {str(e)}")

    def get_supported_extensions(self) -> list[str]:
        """Get list of supported file extensions."""
        return list(self._loaders.keys())

    def can_load(self, file_path: Union[str, Path]) -> bool:
        """Check if this loader can handle the given file."""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        return extension in self._loaders

    def _load_csv(self, file_path: Path) -> pd.DataFrame:
        """
        Load a CSV file with automatic delimiter detection.

        Args:
            file_path: Path to the CSV file.

        Returns:
            DataFrame with loaded data.
        """
        # Try common delimiters
        delimiters = [",", ";", "\t", "|"]

        for delimiter in delimiters:
            try:
                df = pd.read_csv(
                    file_path,
                    delimiter=delimiter,
                    encoding="utf-8",
                    on_bad_lines="warn",
                )
                # If we got more than one column, this delimiter worked
                if len(df.columns) > 1:
                    return df
            except Exception:
                continue

        # Fallback: let pandas detect
        return pd.read_csv(file_path, encoding="utf-8", on_bad_lines="warn")

    def _load_excel(
        self, file_path: Path, sheet_name: Optional[Union[str, int]] = 0
    ) -> pd.DataFrame:
        """
        Load an Excel file (XLSX or XLS).

        Args:
            file_path: Path to the Excel file.
            sheet_name: Sheet to load (default: first sheet).

        Returns:
            DataFrame with loaded data.
        """
        return pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")

    def load_excel_sheets(self, file_path: Union[str, Path]) -> dict[str, pd.DataFrame]:
        """
        Load all sheets from an Excel file.

        Args:
            file_path: Path to the Excel file.

        Returns:
            Dictionary mapping sheet names to DataFrames.
        """
        file_path = Path(file_path)
        self._file_validator.validate_or_raise(file_path)

        excel_file = pd.ExcelFile(file_path, engine="openpyxl")
        sheets = {}

        for sheet_name in excel_file.sheet_names:
            sheets[sheet_name] = pd.read_excel(excel_file, sheet_name=sheet_name)

        return sheets

    def _load_sqlite(
        self, file_path: Path, table_name: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load data from a SQLite database.

        Args:
            file_path: Path to the SQLite database file.
            table_name: Specific table to load. If None, loads first table.

        Returns:
            DataFrame with loaded data.
        """
        conn = sqlite3.connect(file_path)

        try:
            # Get list of tables
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row[0] for row in cursor.fetchall()]

            if not tables:
                raise DataLoadError(f"No tables found in SQLite database: {file_path}")

            # Determine which table to load
            target_table = table_name if table_name else tables[0]

            if target_table not in tables:
                raise DataLoadError(
                    f"Table '{target_table}' not found. "
                    f"Available tables: {', '.join(tables)}"
                )

            logger.info(f"Loading table '{target_table}' from SQLite database")
            df = pd.read_sql_query(f"SELECT * FROM [{target_table}]", conn)
            return df

        finally:
            conn.close()

    def get_sqlite_tables(self, file_path: Union[str, Path]) -> list[str]:
        """
        Get list of tables in a SQLite database.

        Args:
            file_path: Path to the SQLite database file.

        Returns:
            List of table names.
        """
        file_path = Path(file_path)
        self._file_validator.validate_or_raise(file_path)

        conn = sqlite3.connect(file_path)
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

    def load_sqlite_table(
        self, file_path: Union[str, Path], table_name: str
    ) -> pd.DataFrame:
        """
        Load a specific table from a SQLite database.

        Args:
            file_path: Path to the SQLite database file.
            table_name: Name of the table to load.

        Returns:
            DataFrame with loaded data.
        """
        file_path = Path(file_path)
        self._file_validator.validate_or_raise(file_path)
        return self._load_sqlite(file_path, table_name)

    def _load_json(self, file_path: Path) -> pd.DataFrame:
        """
        Load a JSON file.
        Handles both array of records and nested structures.

        Args:
            file_path: Path to the JSON file.

        Returns:
            DataFrame with loaded data.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle different JSON structures
        if isinstance(data, list):
            # Array of records
            return pd.json_normalize(data)
        elif isinstance(data, dict):
            # Could be nested or a single record
            if all(isinstance(v, list) for v in data.values()):
                # Column-oriented data
                return pd.DataFrame(data)
            else:
                # Try to normalize nested structure
                return pd.json_normalize(data)
        else:
            raise DataLoadError(f"Unsupported JSON structure in {file_path}")

    def _load_parquet(self, file_path: Path) -> pd.DataFrame:
        """
        Load a Parquet file.

        Args:
            file_path: Path to the Parquet file.

        Returns:
            DataFrame with loaded data.
        """
        return pd.read_parquet(file_path)
