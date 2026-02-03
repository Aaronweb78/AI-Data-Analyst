"""
Descriptive analyzer service.
Handles descriptive analytics: counts, sums, aggregations, distributions.
"""

import logging
import re

from models.analysis_request import AnalysisRequest
from models.question_type import QuestionType
from services.analysis.base_analyzer import BaseAnalyzer

logger = logging.getLogger(__name__)


class DescriptiveAnalyzer(BaseAnalyzer):
    """
    Analyzer for descriptive analytics.
    Handles questions about what happened in the data.
    """

    def get_analyzer_name(self) -> str:
        return "Descriptive Analyzer"

    def get_supported_question_types(self) -> list[QuestionType]:
        return [QuestionType.DESCRIPTIVE, QuestionType.EXPLORATORY, QuestionType.COMPARATIVE]

    def get_capabilities(self) -> list[str]:
        return [
            "Count and frequency analysis",
            "Sum, average, median calculations",
            "Group-by aggregations",
            "Top N / Bottom N queries",
            "Distribution analysis",
            "Pivot tables and cross-tabulations",
            "Basic statistical summaries",
        ]

    def _generate_code(self, request: AnalysisRequest) -> str:
        """Generate code for descriptive analysis."""
        # Try LLM generation first
        prompt = self._prompt_builder.build_descriptive_analysis_prompt(
            request.question,
            request.schema,
        )

        code = self._generate_with_llm(prompt)

        if code:
            return code

        # Fallback to rule-based code generation
        return self._generate_fallback_code(request)

    def _generate_fallback_code(self, request: AnalysisRequest) -> str:
        """
        Generate code using rule-based heuristics when LLM is unavailable.

        Args:
            request: The analysis request.

        Returns:
            Generated Python code.
        """
        question = request.question.lower()
        schema = request.schema

        # Pattern matching for common questions
        if any(word in question for word in ["how many", "count", "number of"]):
            return self._generate_count_code(question, schema)

        if any(word in question for word in ["total", "sum"]):
            return self._generate_sum_code(question, schema)

        if any(word in question for word in ["average", "mean", "avg"]):
            return self._generate_average_code(question, schema)

        if any(word in question for word in ["top", "highest", "most", "best"]):
            return self._generate_top_n_code(question, schema)

        if any(word in question for word in ["bottom", "lowest", "least", "worst"]):
            return self._generate_bottom_n_code(question, schema)

        if any(word in question for word in ["group", "by", "per", "each"]):
            return self._generate_groupby_code(question, schema)

        if any(word in question for word in ["describe", "summary", "overview", "statistics"]):
            return self._generate_describe_code(schema)

        if any(word in question for word in ["unique", "distinct"]):
            return self._generate_unique_code(question, schema)

        # Default: show basic info
        return self._generate_describe_code(schema)

    def _generate_count_code(self, question: str, schema) -> str:
        """Generate count analysis code."""
        # Check if counting specific column values
        for col in schema.column_names:
            if col.lower() in question:
                return f"""
# Count values in {col}
result = df['{col}'].value_counts()
"""

        # Overall row count
        return """
# Count total rows
result = len(df)
"""

    def _generate_sum_code(self, question: str, schema) -> str:
        """Generate sum analysis code."""
        numeric_cols = schema.numeric_columns

        if not numeric_cols:
            return "result = 'No numeric columns found for sum calculation'"

        # Try to find mentioned column
        for col in numeric_cols:
            if col.lower() in question:
                # Check for groupby
                group_col = self._find_groupby_column(question, schema)
                if group_col:
                    return f"""
# Sum of {col} grouped by {group_col}
result = df.groupby('{group_col}')['{col}'].sum().sort_values(ascending=False)
"""
                return f"""
# Total sum of {col}
result = df['{col}'].sum()
"""

        # Default to first numeric column
        col = numeric_cols[0]
        return f"""
# Total sum of {col}
result = df['{col}'].sum()
"""

    def _generate_average_code(self, question: str, schema) -> str:
        """Generate average analysis code."""
        numeric_cols = schema.numeric_columns

        if not numeric_cols:
            return "result = 'No numeric columns found for average calculation'"

        # Try to find mentioned column
        for col in numeric_cols:
            if col.lower() in question:
                # Check for groupby
                group_col = self._find_groupby_column(question, schema)
                if group_col:
                    return f"""
# Average of {col} grouped by {group_col}
result = df.groupby('{group_col}')['{col}'].mean().sort_values(ascending=False)
"""
                return f"""
# Average of {col}
result = df['{col}'].mean()
"""

        # Default to first numeric column
        col = numeric_cols[0]
        return f"""
# Average of {col}
result = df['{col}'].mean()
"""

    def _generate_top_n_code(self, question: str, schema) -> str:
        """Generate top N analysis code."""
        # Extract N from question
        n = self._extract_number(question) or 10

        numeric_cols = schema.numeric_columns

        if not numeric_cols:
            return f"""
# Top {n} rows
result = df.head({n})
"""

        # Find column to sort by
        sort_col = None
        for col in numeric_cols:
            if col.lower() in question:
                sort_col = col
                break

        if not sort_col:
            sort_col = numeric_cols[0]

        return f"""
# Top {n} by {sort_col}
result = df.nlargest({n}, '{sort_col}')
"""

    def _generate_bottom_n_code(self, question: str, schema) -> str:
        """Generate bottom N analysis code."""
        n = self._extract_number(question) or 10

        numeric_cols = schema.numeric_columns

        if not numeric_cols:
            return f"""
# Bottom {n} rows
result = df.tail({n})
"""

        # Find column to sort by
        sort_col = None
        for col in numeric_cols:
            if col.lower() in question:
                sort_col = col
                break

        if not sort_col:
            sort_col = numeric_cols[0]

        return f"""
# Bottom {n} by {sort_col}
result = df.nsmallest({n}, '{sort_col}')
"""

    def _generate_groupby_code(self, question: str, schema) -> str:
        """Generate group by analysis code."""
        categorical_cols = schema.categorical_columns
        numeric_cols = schema.numeric_columns

        if not categorical_cols:
            return "result = 'No categorical columns found for grouping'"

        # Find group column
        group_col = self._find_groupby_column(question, schema) or categorical_cols[0]

        if numeric_cols:
            agg_col = numeric_cols[0]
            for col in numeric_cols:
                if col.lower() in question:
                    agg_col = col
                    break

            return f"""
# Group by {group_col}
result = df.groupby('{group_col}')['{agg_col}'].agg(['count', 'sum', 'mean']).sort_values('sum', ascending=False)
"""

        return f"""
# Group by {group_col} with counts
result = df.groupby('{group_col}').size().sort_values(ascending=False)
"""

    def _generate_describe_code(self, schema) -> str:
        """Generate descriptive statistics code."""
        return """
# Dataset summary statistics
result = df.describe(include='all')
"""

    def _generate_unique_code(self, question: str, schema) -> str:
        """Generate unique values code."""
        # Find column
        for col in schema.column_names:
            if col.lower() in question:
                return f"""
# Unique values in {col}
result = df['{col}'].unique()
"""

        return """
# Unique value counts for all columns
result = df.nunique()
"""

    def _find_groupby_column(self, question: str, schema) -> str | None:
        """Find a column mentioned for grouping."""
        keywords = ["by", "per", "each", "for"]
        question_lower = question.lower()

        for keyword in keywords:
            if keyword in question_lower:
                # Look for column name after keyword
                for col in schema.column_names:
                    if col.lower() in question_lower:
                        return col

        return None

    def _extract_number(self, text: str) -> int | None:
        """Extract a number from text."""
        match = re.search(r"\b(\d+)\b", text)
        if match:
            return int(match.group(1))
        return None
