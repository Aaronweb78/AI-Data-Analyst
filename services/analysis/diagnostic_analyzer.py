"""
Diagnostic analyzer service.
Handles diagnostic analytics: correlations, trends, anomalies, patterns.
"""

import logging

from models.analysis_request import AnalysisRequest
from models.question_type import QuestionType
from services.analysis.base_analyzer import BaseAnalyzer

logger = logging.getLogger(__name__)


class DiagnosticAnalyzer(BaseAnalyzer):
    """
    Analyzer for diagnostic analytics.
    Handles questions about why things happened in the data.
    """

    def get_analyzer_name(self) -> str:
        return "Diagnostic Analyzer"

    def get_supported_question_types(self) -> list[QuestionType]:
        return [QuestionType.DIAGNOSTIC]

    def get_capabilities(self) -> list[str]:
        return [
            "Correlation analysis (Pearson, Spearman)",
            "Trend detection and analysis",
            "Anomaly detection (IQR, Z-score)",
            "Pattern recognition",
            "Root cause investigation",
            "Comparative analysis between groups",
            "Seasonal decomposition",
        ]

    def _generate_code(self, request: AnalysisRequest) -> str:
        """Generate code for diagnostic analysis."""
        # Try LLM generation first
        prompt = self._prompt_builder.build_diagnostic_analysis_prompt(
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

        # Pattern matching for diagnostic questions
        if any(word in question for word in ["correlat", "relationship", "related"]):
            return self._generate_correlation_code(question, schema)

        if any(word in question for word in ["trend", "over time", "change"]):
            return self._generate_trend_code(question, schema)

        if any(word in question for word in ["anomal", "outlier", "unusual", "strange"]):
            return self._generate_anomaly_code(question, schema)

        if any(word in question for word in ["why", "reason", "cause", "factor"]):
            return self._generate_factor_analysis_code(question, schema)

        if any(word in question for word in ["pattern", "distribution"]):
            return self._generate_pattern_code(question, schema)

        if any(word in question for word in ["compare", "difference", "versus", "vs"]):
            return self._generate_comparison_code(question, schema)

        # Default: correlation matrix
        return self._generate_correlation_code(question, schema)

    def _generate_correlation_code(self, question: str, schema) -> str:
        """Generate correlation analysis code."""
        numeric_cols = schema.numeric_columns

        if len(numeric_cols) < 2:
            return "result = 'Need at least 2 numeric columns for correlation analysis'"

        # Check if specific columns mentioned
        mentioned_cols = [col for col in numeric_cols if col.lower() in question]

        if len(mentioned_cols) >= 2:
            col1, col2 = mentioned_cols[:2]
            return f"""
# Correlation between {col1} and {col2}
correlation = df['{col1}'].corr(df['{col2}'])
result = {{
    'columns': ('{col1}', '{col2}'),
    'correlation': correlation,
    'interpretation': 'Strong positive' if correlation > 0.7 else
                      'Strong negative' if correlation < -0.7 else
                      'Moderate positive' if correlation > 0.4 else
                      'Moderate negative' if correlation < -0.4 else
                      'Weak or no correlation'
}}
"""

        # Full correlation matrix
        return f"""
# Correlation matrix for numeric columns
numeric_cols = {numeric_cols[:10]}  # Limit to 10 columns
corr_matrix = df[numeric_cols].corr()

# Find strongest correlations (excluding self-correlation)
import numpy as np
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
corr_pairs = corr_matrix.where(mask).stack().sort_values(ascending=False)

result = {{
    'correlation_matrix': corr_matrix,
    'top_positive_correlations': corr_pairs.head(5).to_dict(),
    'top_negative_correlations': corr_pairs.tail(5).to_dict()
}}
"""

    def _generate_trend_code(self, question: str, schema) -> str:
        """Generate trend analysis code."""
        datetime_cols = schema.datetime_columns
        numeric_cols = schema.numeric_columns

        if not datetime_cols:
            # Try to find a column that could be sequential
            if not numeric_cols:
                return "result = 'No datetime or numeric columns found for trend analysis'"
            return f"""
# Trend analysis without datetime (using row order)
import numpy as np
col = '{numeric_cols[0]}'
x = np.arange(len(df))
y = df[col].values

# Simple linear regression for trend
valid_mask = ~np.isnan(y)
if valid_mask.sum() > 1:
    slope, intercept = np.polyfit(x[valid_mask], y[valid_mask], 1)
    trend_direction = 'increasing' if slope > 0 else 'decreasing'
    result = {{
        'column': col,
        'slope': slope,
        'trend_direction': trend_direction,
        'percent_change': ((y[valid_mask][-1] - y[valid_mask][0]) / y[valid_mask][0] * 100) if y[valid_mask][0] != 0 else None
    }}
else:
    result = 'Insufficient data for trend analysis'
"""

        date_col = datetime_cols[0]
        value_col = numeric_cols[0] if numeric_cols else None

        if not value_col:
            return f"""
# Trend analysis: count over time
df_sorted = df.sort_values('{date_col}')
df_sorted['{date_col}'] = pd.to_datetime(df_sorted['{date_col}'], errors='coerce')
result = df_sorted.groupby(df_sorted['{date_col}'].dt.to_period('M')).size()
"""

        return f"""
# Trend analysis: {value_col} over {date_col}
df_sorted = df.sort_values('{date_col}')
df_sorted['{date_col}'] = pd.to_datetime(df_sorted['{date_col}'], errors='coerce')

# Group by time period and aggregate
trend_data = df_sorted.groupby(df_sorted['{date_col}'].dt.to_period('M'))['{value_col}'].agg(['mean', 'sum', 'count'])

# Calculate overall trend
import numpy as np
values = trend_data['mean'].values
if len(values) > 1:
    x = np.arange(len(values))
    valid_mask = ~np.isnan(values)
    if valid_mask.sum() > 1:
        slope, _ = np.polyfit(x[valid_mask], values[valid_mask], 1)
        trend_direction = 'increasing' if slope > 0 else 'decreasing'
    else:
        slope = 0
        trend_direction = 'insufficient data'
else:
    slope = 0
    trend_direction = 'insufficient data'

result = {{
    'trend_data': trend_data,
    'slope': slope,
    'trend_direction': trend_direction,
    'start_value': values[0] if len(values) > 0 else None,
    'end_value': values[-1] if len(values) > 0 else None
}}
"""

    def _generate_anomaly_code(self, question: str, schema) -> str:
        """Generate anomaly detection code."""
        numeric_cols = schema.numeric_columns

        if not numeric_cols:
            return "result = 'No numeric columns found for anomaly detection'"

        # Find specific column if mentioned
        target_col = None
        for col in numeric_cols:
            if col.lower() in question:
                target_col = col
                break

        if not target_col:
            target_col = numeric_cols[0]

        return f"""
# Anomaly detection using IQR method
col = '{target_col}'
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Identify outliers
outliers_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
outliers = df[outliers_mask]

# Z-score method as well
mean_val = df[col].mean()
std_val = df[col].std()
z_scores = (df[col] - mean_val) / std_val if std_val > 0 else pd.Series([0] * len(df))
z_outliers = df[abs(z_scores) > 3]

result = {{
    'column': col,
    'total_rows': len(df),
    'iqr_method': {{
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outlier_count': len(outliers),
        'outlier_percentage': len(outliers) / len(df) * 100,
        'outliers': outliers.head(10)
    }},
    'zscore_method': {{
        'mean': mean_val,
        'std': std_val,
        'outlier_count': len(z_outliers),
        'outlier_percentage': len(z_outliers) / len(df) * 100
    }}
}}
"""

    def _generate_factor_analysis_code(self, question: str, schema) -> str:
        """Generate factor analysis code."""
        numeric_cols = schema.numeric_columns
        categorical_cols = schema.categorical_columns

        if not numeric_cols:
            return "result = 'No numeric columns found for factor analysis'"

        if categorical_cols:
            cat_col = categorical_cols[0]
            num_col = numeric_cols[0]

            return f"""
# Factor analysis: impact of {cat_col} on {num_col}
group_stats = df.groupby('{cat_col}')['{num_col}'].agg(['mean', 'std', 'count', 'min', 'max'])
group_stats = group_stats.sort_values('mean', ascending=False)

# Overall statistics
overall_mean = df['{num_col}'].mean()
overall_std = df['{num_col}'].std()

# Calculate effect size (difference from overall mean)
group_stats['diff_from_mean'] = group_stats['mean'] - overall_mean
group_stats['effect_size'] = group_stats['diff_from_mean'] / overall_std if overall_std > 0 else 0

result = {{
    'factor': '{cat_col}',
    'target': '{num_col}',
    'overall_mean': overall_mean,
    'group_statistics': group_stats,
    'highest_impact': group_stats.index[0] if len(group_stats) > 0 else None,
    'lowest_impact': group_stats.index[-1] if len(group_stats) > 0 else None
}}
"""

        # No categorical columns - correlation-based analysis
        return self._generate_correlation_code(question, schema)

    def _generate_pattern_code(self, question: str, schema) -> str:
        """Generate pattern analysis code."""
        categorical_cols = schema.categorical_columns
        numeric_cols = schema.numeric_columns

        if categorical_cols:
            cat_col = categorical_cols[0]
            return f"""
# Pattern analysis: distribution of {cat_col}
value_counts = df['{cat_col}'].value_counts()
percentages = df['{cat_col}'].value_counts(normalize=True) * 100

result = {{
    'column': '{cat_col}',
    'value_distribution': value_counts.to_dict(),
    'percentages': percentages.to_dict(),
    'mode': value_counts.index[0] if len(value_counts) > 0 else None,
    'mode_frequency': value_counts.iloc[0] if len(value_counts) > 0 else None,
    'unique_values': len(value_counts)
}}
"""

        if numeric_cols:
            num_col = numeric_cols[0]
            return f"""
# Pattern analysis: distribution of {num_col}
import numpy as np

col = '{num_col}'
data = df[col].dropna()

# Calculate distribution statistics
result = {{
    'column': col,
    'count': len(data),
    'mean': data.mean(),
    'median': data.median(),
    'std': data.std(),
    'skewness': data.skew(),
    'kurtosis': data.kurtosis(),
    'quartiles': {{
        'Q1': data.quantile(0.25),
        'Q2': data.quantile(0.50),
        'Q3': data.quantile(0.75)
    }},
    'distribution_shape': 'right-skewed' if data.skew() > 0.5 else
                         'left-skewed' if data.skew() < -0.5 else
                         'approximately normal'
}}
"""

        return "result = 'No columns available for pattern analysis'"

    def _generate_comparison_code(self, question: str, schema) -> str:
        """Generate comparison analysis code."""
        categorical_cols = schema.categorical_columns
        numeric_cols = schema.numeric_columns

        if not categorical_cols or not numeric_cols:
            return "result = 'Need categorical and numeric columns for comparison'"

        cat_col = categorical_cols[0]
        num_col = numeric_cols[0]

        return f"""
# Comparison analysis: {num_col} across {cat_col} groups
comparison = df.groupby('{cat_col}')['{num_col}'].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
comparison = comparison.sort_values('mean', ascending=False)

# Statistical comparison
overall_mean = df['{num_col}'].mean()
comparison['vs_overall'] = ((comparison['mean'] - overall_mean) / overall_mean * 100).round(2)

result = {{
    'comparison_by': '{cat_col}',
    'metric': '{num_col}',
    'statistics': comparison,
    'overall_mean': overall_mean,
    'best_performer': comparison.index[0] if len(comparison) > 0 else None,
    'worst_performer': comparison.index[-1] if len(comparison) > 0 else None
}}
"""
