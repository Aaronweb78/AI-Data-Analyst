"""
Data schema models for representing dataset metadata.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


def _convert_to_json_serializable(obj: Any) -> Any:
    """Convert numpy/pandas types to JSON-serializable Python types."""
    import numpy as np
    import pandas as pd

    if obj is None:
        return None
    if isinstance(obj, dict):
        return {_convert_to_json_serializable(k): _convert_to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_to_json_serializable(item) for item in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(obj)
    if pd.isna(obj):
        return None
    return obj


@dataclass
class ColumnInfo:
    """
    Information about a single column in a dataset.
    """

    name: str
    dtype: str  # pandas dtype as string
    semantic_type: str  # 'numeric', 'categorical', 'datetime', 'text', 'boolean'
    nullable: bool
    null_count: int
    null_percentage: float
    unique_count: int
    sample_values: list[Any] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)  # min, max, mean, etc.

    @property
    def is_numeric(self) -> bool:
        """Check if the column is numeric."""
        return self.semantic_type == "numeric"

    @property
    def is_datetime(self) -> bool:
        """Check if the column is a datetime type."""
        return self.semantic_type == "datetime"

    @property
    def is_categorical(self) -> bool:
        """Check if the column is categorical."""
        return self.semantic_type == "categorical"

    @property
    def is_text(self) -> bool:
        """Check if the column contains text data."""
        return self.semantic_type == "text"

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "semantic_type": self.semantic_type,
            "nullable": self.nullable,
            "null_count": int(self.null_count),
            "null_percentage": round(float(self.null_percentage), 2),
            "unique_count": int(self.unique_count),
            "sample_values": _convert_to_json_serializable(self.sample_values[:5]),
            "statistics": _convert_to_json_serializable(self.statistics),
        }

    def get_summary(self) -> str:
        """Get a text summary of the column."""
        parts = [
            f"Column '{self.name}':",
            f"  Type: {self.semantic_type} ({self.dtype})",
            f"  Unique values: {self.unique_count}",
            f"  Null: {self.null_percentage:.1f}%",
        ]
        if self.sample_values:
            samples = ", ".join(str(v) for v in self.sample_values[:3])
            parts.append(f"  Samples: {samples}")
        return "\n".join(parts)


@dataclass
class DataSchema:
    """
    Complete schema information for a dataset.
    """

    source_name: str
    row_count: int
    column_count: int
    columns: list[ColumnInfo] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    file_size_bytes: Optional[int] = None
    memory_usage_bytes: Optional[int] = None

    @property
    def column_names(self) -> list[str]:
        """Get list of all column names."""
        return [col.name for col in self.columns]

    @property
    def numeric_columns(self) -> list[str]:
        """Get list of numeric column names."""
        return [col.name for col in self.columns if col.is_numeric]

    @property
    def datetime_columns(self) -> list[str]:
        """Get list of datetime column names."""
        return [col.name for col in self.columns if col.is_datetime]

    @property
    def categorical_columns(self) -> list[str]:
        """Get list of categorical column names."""
        return [col.name for col in self.columns if col.is_categorical]

    @property
    def text_columns(self) -> list[str]:
        """Get list of text column names."""
        return [col.name for col in self.columns if col.is_text]

    def get_column(self, name: str) -> Optional[ColumnInfo]:
        """
        Get column info by name.

        Args:
            name: Column name to look up.

        Returns:
            ColumnInfo if found, None otherwise.
        """
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "source_name": self.source_name,
            "row_count": int(self.row_count),
            "column_count": int(self.column_count),
            "columns": [col.to_dict() for col in self.columns],
            "created_at": self.created_at.isoformat(),
            "file_size_bytes": int(self.file_size_bytes) if self.file_size_bytes else None,
            "memory_usage_bytes": int(self.memory_usage_bytes) if self.memory_usage_bytes else None,
        }

    def to_llm_context(self) -> str:
        """
        Generate a text representation suitable for LLM context.

        Returns:
            String representation of the schema for use in LLM prompts.
        """
        lines = [
            f"Dataset: {self.source_name}",
            f"Rows: {self.row_count:,}",
            f"Columns: {self.column_count}",
            "",
            "Column Details:",
        ]

        for col in self.columns:
            col_line = f"- {col.name} ({col.semantic_type}, {col.dtype})"
            if col.null_percentage > 0:
                col_line += f" [{col.null_percentage:.1f}% null]"
            if col.unique_count <= 10 and col.sample_values:
                col_line += f" values: {col.sample_values}"
            elif col.statistics:
                stats = col.statistics
                if "min" in stats and "max" in stats:
                    col_line += f" range: [{stats['min']}, {stats['max']}]"
            lines.append(col_line)

        return "\n".join(lines)

    def get_summary(self) -> str:
        """Get a brief summary of the schema."""
        return (
            f"Dataset '{self.source_name}' with {self.row_count:,} rows and "
            f"{self.column_count} columns ({len(self.numeric_columns)} numeric, "
            f"{len(self.categorical_columns)} categorical, "
            f"{len(self.datetime_columns)} datetime)"
        )
