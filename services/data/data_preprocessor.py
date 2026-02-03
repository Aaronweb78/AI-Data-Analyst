"""
Data preprocessing service.
Cleans, normalizes, and prepares data for analysis.
Single Responsibility: Only transforms data, does not load or validate.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Preprocesses data for analysis.
    Handles cleaning, normalization, and type conversion.
    """

    def preprocess(
        self,
        df: pd.DataFrame,
        handle_missing: bool = True,
        convert_dates: bool = True,
        normalize_column_names: bool = True,
    ) -> pd.DataFrame:
        """
        Apply standard preprocessing to a DataFrame.

        Args:
            df: The DataFrame to preprocess.
            handle_missing: Whether to handle missing values.
            convert_dates: Whether to convert date-like columns.
            normalize_column_names: Whether to normalize column names.

        Returns:
            Preprocessed DataFrame.
        """
        df = df.copy()

        if normalize_column_names:
            df = self._normalize_column_names(df)

        if convert_dates:
            df = self._convert_date_columns(df)

        if handle_missing:
            df = self._handle_missing_values(df)

        return df

    def _normalize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize column names to be clean and consistent.

        Args:
            df: The DataFrame to process.

        Returns:
            DataFrame with normalized column names.
        """
        new_names = {}
        for col in df.columns:
            # Convert to string, strip whitespace, replace spaces with underscores
            new_name = str(col).strip()
            new_name = new_name.replace(" ", "_")
            new_name = new_name.replace("-", "_")
            # Remove special characters except underscore
            new_name = "".join(c for c in new_name if c.isalnum() or c == "_")
            new_names[col] = new_name

        return df.rename(columns=new_names)

    def _convert_date_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attempt to convert object columns that look like dates.

        Args:
            df: The DataFrame to process.

        Returns:
            DataFrame with converted date columns.
        """
        for col in df.columns:
            if df[col].dtype == object:
                # Try to convert to datetime
                try:
                    sample = df[col].dropna().head(10)
                    if len(sample) > 0:
                        pd.to_datetime(sample, errors="raise")
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                        logger.debug(f"Converted column '{col}' to datetime")
                except (ValueError, TypeError):
                    pass  # Not a date column

        return df

    def _handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = "preserve",
    ) -> pd.DataFrame:
        """
        Handle missing values in the DataFrame.

        Args:
            df: The DataFrame to process.
            strategy: Strategy for handling missing values:
                      'preserve' - keep as NaN (default)
                      'drop_rows' - drop rows with any missing values
                      'drop_columns' - drop columns with any missing values
                      'fill_mean' - fill numeric with mean, others with mode

        Returns:
            DataFrame with missing values handled.
        """
        if strategy == "preserve":
            return df
        elif strategy == "drop_rows":
            return df.dropna()
        elif strategy == "drop_columns":
            return df.dropna(axis=1)
        elif strategy == "fill_mean":
            return self._fill_missing_smart(df)
        else:
            return df

    def _fill_missing_smart(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing values intelligently based on column type.

        Args:
            df: The DataFrame to process.

        Returns:
            DataFrame with missing values filled.
        """
        df = df.copy()

        for col in df.columns:
            if df[col].isna().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Fill numeric with median (more robust than mean)
                    df[col] = df[col].fillna(df[col].median())
                elif pd.api.types.is_datetime64_any_dtype(df[col]):
                    # Leave datetime NaT as is
                    pass
                else:
                    # Fill categorical/text with mode
                    mode = df[col].mode()
                    if len(mode) > 0:
                        df[col] = df[col].fillna(mode.iloc[0])

        return df

    def remove_duplicates(
        self,
        df: pd.DataFrame,
        subset: Optional[list[str]] = None,
        keep: str = "first",
    ) -> pd.DataFrame:
        """
        Remove duplicate rows from DataFrame.

        Args:
            df: The DataFrame to process.
            subset: Columns to consider for duplicates (None = all columns).
            keep: Which duplicate to keep ('first', 'last', False).

        Returns:
            DataFrame with duplicates removed.
        """
        original_count = len(df)
        df = df.drop_duplicates(subset=subset, keep=keep)
        removed_count = original_count - len(df)

        if removed_count > 0:
            logger.info(f"Removed {removed_count} duplicate rows")

        return df

    def remove_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[list[str]] = None,
        method: str = "iqr",
        threshold: float = 1.5,
    ) -> pd.DataFrame:
        """
        Remove outliers from numeric columns.

        Args:
            df: The DataFrame to process.
            columns: Columns to check for outliers (None = all numeric).
            method: Method for outlier detection ('iqr' or 'zscore').
            threshold: Threshold for outlier detection.

        Returns:
            DataFrame with outliers removed.
        """
        df = df.copy()

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        mask = pd.Series(True, index=df.index)

        for col in columns:
            if col not in df.columns:
                continue

            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                col_mask = (df[col] >= lower) & (df[col] <= upper)
            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    z_scores = np.abs((df[col] - mean) / std)
                    col_mask = z_scores <= threshold
                else:
                    col_mask = pd.Series(True, index=df.index)
            else:
                col_mask = pd.Series(True, index=df.index)

            # Keep NaN values (don't mark as outliers)
            col_mask = col_mask | df[col].isna()
            mask = mask & col_mask

        original_count = len(df)
        df = df[mask]
        removed_count = original_count - len(df)

        if removed_count > 0:
            logger.info(f"Removed {removed_count} outlier rows using {method} method")

        return df

    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: Optional[list[str]] = None,
        method: str = "label",
    ) -> tuple[pd.DataFrame, dict]:
        """
        Encode categorical columns.

        Args:
            df: The DataFrame to process.
            columns: Columns to encode (None = auto-detect).
            method: Encoding method ('label' or 'onehot').

        Returns:
            Tuple of (encoded DataFrame, encoding mapping).
        """
        df = df.copy()
        encoding_map = {}

        if columns is None:
            columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

        for col in columns:
            if col not in df.columns:
                continue

            if method == "label":
                # Label encoding
                categories = df[col].dropna().unique()
                mapping = {cat: i for i, cat in enumerate(categories)}
                df[col] = df[col].map(mapping)
                encoding_map[col] = mapping
            elif method == "onehot":
                # One-hot encoding
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                encoding_map[col] = list(dummies.columns)

        return df, encoding_map

    def normalize_numeric(
        self,
        df: pd.DataFrame,
        columns: Optional[list[str]] = None,
        method: str = "minmax",
    ) -> tuple[pd.DataFrame, dict]:
        """
        Normalize numeric columns.

        Args:
            df: The DataFrame to process.
            columns: Columns to normalize (None = all numeric).
            method: Normalization method ('minmax' or 'zscore').

        Returns:
            Tuple of (normalized DataFrame, normalization parameters).
        """
        df = df.copy()
        params = {}

        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        for col in columns:
            if col not in df.columns:
                continue

            if method == "minmax":
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val > min_val:
                    df[col] = (df[col] - min_val) / (max_val - min_val)
                params[col] = {"min": min_val, "max": max_val}
            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
                params[col] = {"mean": mean, "std": std}

        return df, params

    def filter_columns(
        self,
        df: pd.DataFrame,
        include: Optional[list[str]] = None,
        exclude: Optional[list[str]] = None,
        min_non_null_ratio: float = 0.0,
    ) -> pd.DataFrame:
        """
        Filter columns based on criteria.

        Args:
            df: The DataFrame to process.
            include: Columns to include (None = all).
            exclude: Columns to exclude.
            min_non_null_ratio: Minimum ratio of non-null values (0.0-1.0).

        Returns:
            DataFrame with filtered columns.
        """
        columns = list(df.columns)

        if include is not None:
            columns = [c for c in columns if c in include]

        if exclude is not None:
            columns = [c for c in columns if c not in exclude]

        if min_non_null_ratio > 0:
            columns = [
                c for c in columns
                if df[c].notna().sum() / len(df) >= min_non_null_ratio
            ]

        return df[columns]
