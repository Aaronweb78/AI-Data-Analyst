"""
Context builder service.
Builds context for LLM prompts from data and schema.
"""

import logging
from typing import Optional

import pandas as pd

from models.data_schema import DataSchema
from services.data.schema_extractor import SchemaExtractor

logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    Builds context strings for LLM prompts.
    Creates informative summaries of data and schema.
    """

    def __init__(self, schema_extractor: SchemaExtractor) -> None:
        """
        Initialize the context builder.

        Args:
            schema_extractor: Schema extractor for analyzing data.
        """
        self._schema_extractor = schema_extractor

    def build_context(
        self,
        df: pd.DataFrame,
        schema: Optional[DataSchema] = None,
        question: str = "",
        max_length: int = 2000,
    ) -> str:
        """
        Build a context string for LLM prompts.

        Args:
            df: The DataFrame to build context for.
            schema: Optional pre-computed schema.
            question: The user's question (for relevance filtering).
            max_length: Maximum context length in characters.

        Returns:
            Context string suitable for LLM prompts.
        """
        if schema is None:
            schema = self._schema_extractor.extract_schema(df)

        parts = []

        # Add schema summary
        parts.append(self._build_schema_context(schema))

        # Add sample data if space permits
        sample_context = self._build_sample_context(df, schema)
        if len("\n\n".join(parts)) + len(sample_context) < max_length:
            parts.append(sample_context)

        # Add relevant column details
        if question:
            relevant_context = self._build_relevant_context(schema, question)
            if len("\n\n".join(parts)) + len(relevant_context) < max_length:
                parts.append(relevant_context)

        return "\n\n".join(parts)

    def _build_schema_context(self, schema: DataSchema) -> str:
        """Build context from schema information."""
        return schema.to_llm_context()

    def _build_sample_context(
        self, df: pd.DataFrame, schema: DataSchema, n_samples: int = 3
    ) -> str:
        """Build context with sample data."""
        lines = ["Sample Data:"]

        # Get a few sample rows
        sample_df = df.head(n_samples)

        # Format as a simple table
        for i, row in sample_df.iterrows():
            row_str = ", ".join(
                f"{col}={self._format_value(row[col])}"
                for col in sample_df.columns[:10]  # Limit columns
            )
            lines.append(f"  Row {i}: {row_str}")

        return "\n".join(lines)

    def _build_relevant_context(self, schema: DataSchema, question: str) -> str:
        """Build context focused on columns relevant to the question."""
        question_lower = question.lower()

        # Find columns mentioned in the question
        relevant_columns = []
        for col in schema.columns:
            if col.name.lower() in question_lower:
                relevant_columns.append(col)

        if not relevant_columns:
            return ""

        lines = ["Relevant Column Details:"]
        for col in relevant_columns:
            lines.append(col.get_summary())

        return "\n".join(lines)

    def _format_value(self, value) -> str:
        """Format a value for display."""
        if pd.isna(value):
            return "null"
        if isinstance(value, float):
            return f"{value:.2f}"
        if isinstance(value, str) and len(value) > 20:
            return f'"{value[:20]}..."'
        return str(value)

    def build_schema_summary(self, schema: DataSchema) -> str:
        """
        Build a brief schema summary.

        Args:
            schema: The data schema.

        Returns:
            Brief summary string.
        """
        return schema.get_summary()

    def build_column_list(self, schema: DataSchema) -> str:
        """
        Build a simple column list.

        Args:
            schema: The data schema.

        Returns:
            Comma-separated column list.
        """
        return ", ".join(schema.column_names)

    def build_numeric_columns_context(self, schema: DataSchema) -> str:
        """
        Build context for numeric columns.

        Args:
            schema: The data schema.

        Returns:
            Context string for numeric columns.
        """
        numeric_cols = [col for col in schema.columns if col.is_numeric]

        if not numeric_cols:
            return "No numeric columns available."

        lines = ["Numeric Columns:"]
        for col in numeric_cols:
            stats = col.statistics
            stats_str = ""
            if stats:
                parts = []
                if "min" in stats:
                    parts.append(f"min={stats['min']:.2f}")
                if "max" in stats:
                    parts.append(f"max={stats['max']:.2f}")
                if "mean" in stats:
                    parts.append(f"mean={stats['mean']:.2f}")
                stats_str = f" ({', '.join(parts)})"
            lines.append(f"  - {col.name}{stats_str}")

        return "\n".join(lines)

    def build_categorical_columns_context(self, schema: DataSchema) -> str:
        """
        Build context for categorical columns.

        Args:
            schema: The data schema.

        Returns:
            Context string for categorical columns.
        """
        cat_cols = [col for col in schema.columns if col.is_categorical]

        if not cat_cols:
            return "No categorical columns available."

        lines = ["Categorical Columns:"]
        for col in cat_cols:
            values_str = ""
            if col.sample_values:
                values_str = f" (values: {', '.join(str(v) for v in col.sample_values[:5])})"
            lines.append(f"  - {col.name} ({col.unique_count} unique){values_str}")

        return "\n".join(lines)

    def build_datetime_columns_context(self, schema: DataSchema) -> str:
        """
        Build context for datetime columns.

        Args:
            schema: The data schema.

        Returns:
            Context string for datetime columns.
        """
        dt_cols = [col for col in schema.columns if col.is_datetime]

        if not dt_cols:
            return "No datetime columns available."

        lines = ["Datetime Columns:"]
        for col in dt_cols:
            stats = col.statistics
            range_str = ""
            if stats and "min" in stats and "max" in stats:
                range_str = f" (range: {stats['min']} to {stats['max']})"
            lines.append(f"  - {col.name}{range_str}")

        return "\n".join(lines)
