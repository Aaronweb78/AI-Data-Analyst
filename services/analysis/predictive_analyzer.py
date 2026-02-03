"""
Predictive analyzer service.
Handles predictive analytics: forecasting, regression, projections.
"""

import logging
import re

from models.analysis_request import AnalysisRequest
from models.question_type import QuestionType
from services.analysis.base_analyzer import BaseAnalyzer

logger = logging.getLogger(__name__)


class PredictiveAnalyzer(BaseAnalyzer):
    """
    Analyzer for predictive analytics.
    Handles questions about what will happen in the data.
    """

    def get_analyzer_name(self) -> str:
        return "Predictive Analyzer"

    def get_supported_question_types(self) -> list[QuestionType]:
        return [QuestionType.PREDICTIVE, QuestionType.PRESCRIPTIVE]

    def get_capabilities(self) -> list[str]:
        return [
            "Time series forecasting",
            "Linear and polynomial regression",
            "Growth rate calculations (CAGR)",
            "Trend projections",
            "What-if scenario analysis",
            "Confidence intervals",
            "Exponential smoothing",
        ]

    def _generate_code(self, request: AnalysisRequest) -> str:
        """Generate code for predictive analysis."""
        # Try LLM generation first
        prompt = self._prompt_builder.build_predictive_analysis_prompt(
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

        # Pattern matching for predictive questions
        if any(word in question for word in ["forecast", "predict", "next", "future"]):
            return self._generate_forecast_code(question, schema)

        if any(word in question for word in ["growth", "cagr", "rate"]):
            return self._generate_growth_code(question, schema)

        if any(word in question for word in ["regression", "relationship", "if"]):
            return self._generate_regression_code(question, schema)

        if any(word in question for word in ["project", "estimate", "expect"]):
            return self._generate_projection_code(question, schema)

        if any(word in question for word in ["trend", "direction"]):
            return self._generate_trend_forecast_code(question, schema)

        # Default: simple forecast
        return self._generate_forecast_code(question, schema)

    def _generate_forecast_code(self, question: str, schema) -> str:
        """Generate time series forecasting code."""
        datetime_cols = schema.datetime_columns
        numeric_cols = schema.numeric_columns

        # Extract forecast periods from question
        periods = self._extract_forecast_periods(question)

        if not numeric_cols:
            return "result = 'No numeric columns found for forecasting'"

        value_col = None
        for col in numeric_cols:
            if col.lower() in question:
                value_col = col
                break

        if not value_col:
            value_col = numeric_cols[0]

        if datetime_cols:
            date_col = datetime_cols[0]
            return f"""
# Time series forecasting using exponential smoothing
import numpy as np
from datetime import timedelta

# Prepare data
df_sorted = df.sort_values('{date_col}').copy()
df_sorted['{date_col}'] = pd.to_datetime(df_sorted['{date_col}'], errors='coerce')
df_sorted = df_sorted.dropna(subset=['{date_col}', '{value_col}'])

# Aggregate by time period
time_series = df_sorted.groupby(df_sorted['{date_col}'].dt.to_period('M'))['{value_col}'].mean()
values = time_series.values

if len(values) < 3:
    result = 'Insufficient data for forecasting (need at least 3 periods)'
else:
    # Simple exponential smoothing
    alpha = 0.3  # Smoothing factor
    forecast_periods = {periods}

    # Initialize
    smoothed = [values[0]]
    for i in range(1, len(values)):
        smoothed.append(alpha * values[i] + (1 - alpha) * smoothed[-1])

    # Generate forecast
    last_smoothed = smoothed[-1]
    forecasts = [last_smoothed] * forecast_periods

    # Calculate confidence interval based on historical error
    errors = [values[i] - smoothed[i] for i in range(len(values))]
    error_std = np.std(errors) if len(errors) > 1 else 0

    # Future dates
    last_date = time_series.index[-1]
    future_dates = [last_date + i for i in range(1, forecast_periods + 1)]

    result = {{
        'model': 'Exponential Smoothing',
        'target_column': '{value_col}',
        'historical_periods': len(values),
        'forecast_periods': forecast_periods,
        'forecasts': dict(zip([str(d) for d in future_dates], forecasts)),
        'last_actual_value': float(values[-1]),
        'forecast_value': float(forecasts[0]),
        'confidence_interval': {{
            'lower': float(forecasts[0] - 1.96 * error_std),
            'upper': float(forecasts[0] + 1.96 * error_std)
        }},
        'trend': 'stable' if abs(values[-1] - values[0]) / (values[0] + 0.001) < 0.1 else
                 'increasing' if values[-1] > values[0] else 'decreasing'
    }}
"""

        # No datetime column - use row-based forecasting
        return f"""
# Row-based forecasting (no datetime column)
import numpy as np

values = df['{value_col}'].dropna().values
if len(values) < 3:
    result = 'Insufficient data for forecasting'
else:
    # Fit linear trend
    x = np.arange(len(values))
    slope, intercept = np.polyfit(x, values, 1)

    # Forecast
    forecast_periods = {periods}
    future_x = np.arange(len(values), len(values) + forecast_periods)
    forecasts = slope * future_x + intercept

    # Calculate residual standard error
    fitted = slope * x + intercept
    residuals = values - fitted
    std_error = np.std(residuals)

    result = {{
        'model': 'Linear Regression',
        'target_column': '{value_col}',
        'historical_periods': len(values),
        'forecast_periods': forecast_periods,
        'forecasts': list(forecasts),
        'slope': slope,
        'trend': 'increasing' if slope > 0 else 'decreasing',
        'r_squared': 1 - (np.sum(residuals**2) / np.sum((values - np.mean(values))**2)),
        'confidence_interval': {{
            'lower': list(forecasts - 1.96 * std_error),
            'upper': list(forecasts + 1.96 * std_error)
        }}
    }}
"""

    def _generate_growth_code(self, question: str, schema) -> str:
        """Generate growth rate / CAGR code."""
        numeric_cols = schema.numeric_columns
        datetime_cols = schema.datetime_columns

        if not numeric_cols:
            return "result = 'No numeric columns found for growth calculation'"

        value_col = None
        for col in numeric_cols:
            if col.lower() in question:
                value_col = col
                break

        if not value_col:
            value_col = numeric_cols[0]

        if datetime_cols:
            date_col = datetime_cols[0]
            return f"""
# Calculate growth rate and CAGR
import numpy as np

df_sorted = df.sort_values('{date_col}').copy()
df_sorted['{date_col}'] = pd.to_datetime(df_sorted['{date_col}'], errors='coerce')
df_sorted = df_sorted.dropna(subset=['{date_col}', '{value_col}'])

# Get first and last values
first_value = df_sorted['{value_col}'].iloc[0]
last_value = df_sorted['{value_col}'].iloc[-1]

# Calculate time period in years
first_date = df_sorted['{date_col}'].iloc[0]
last_date = df_sorted['{date_col}'].iloc[-1]
years = (last_date - first_date).days / 365.25

if first_value <= 0 or years <= 0:
    result = 'Cannot calculate CAGR: need positive starting value and time period'
else:
    # CAGR formula: (End/Start)^(1/years) - 1
    cagr = (last_value / first_value) ** (1 / years) - 1

    # Year-over-year growth rates
    yearly = df_sorted.groupby(df_sorted['{date_col}'].dt.year)['{value_col}'].sum()
    yoy_growth = yearly.pct_change() * 100

    result = {{
        'column': '{value_col}',
        'start_value': first_value,
        'end_value': last_value,
        'total_change': last_value - first_value,
        'total_change_percent': (last_value - first_value) / first_value * 100,
        'years': years,
        'cagr': cagr * 100,
        'cagr_interpretation': f'{{cagr * 100:.2f}}% compound annual growth rate',
        'yearly_growth_rates': yoy_growth.to_dict()
    }}
"""

        # No datetime - simple growth
        return f"""
# Calculate simple growth rate
import numpy as np

values = df['{value_col}'].dropna().values
if len(values) < 2:
    result = 'Insufficient data for growth calculation'
else:
    first_value = values[0]
    last_value = values[-1]

    if first_value <= 0:
        result = 'Cannot calculate growth: starting value must be positive'
    else:
        total_growth = (last_value - first_value) / first_value * 100
        avg_period_growth = (last_value / first_value) ** (1 / (len(values) - 1)) - 1

        result = {{
            'column': '{value_col}',
            'start_value': float(first_value),
            'end_value': float(last_value),
            'total_growth_percent': float(total_growth),
            'average_period_growth_percent': float(avg_period_growth * 100),
            'periods': len(values)
        }}
"""

    def _generate_regression_code(self, question: str, schema) -> str:
        """Generate regression analysis code."""
        numeric_cols = schema.numeric_columns

        if len(numeric_cols) < 2:
            return "result = 'Need at least 2 numeric columns for regression'"

        # Try to find target variable
        target_col = None
        feature_cols = []

        for col in numeric_cols:
            if col.lower() in question:
                if target_col is None:
                    target_col = col
                else:
                    feature_cols.append(col)

        if not target_col:
            target_col = numeric_cols[0]

        if not feature_cols:
            feature_cols = [c for c in numeric_cols if c != target_col][:3]

        return f"""
# Linear regression analysis
import numpy as np

target = '{target_col}'
features = {feature_cols}

# Prepare data (drop rows with NaN in relevant columns)
clean_df = df[[target] + features].dropna()

if len(clean_df) < 10:
    result = 'Insufficient data for regression (need at least 10 rows)'
else:
    X = clean_df[features].values
    y = clean_df[target].values

    # Add intercept
    X_with_intercept = np.column_stack([np.ones(len(X)), X])

    # OLS regression: beta = (X'X)^-1 X'y
    try:
        beta = np.linalg.lstsq(X_with_intercept, y, rcond=None)[0]

        # Predictions and R-squared
        y_pred = X_with_intercept @ beta
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Coefficients
        coefficients = dict(zip(['intercept'] + features, beta))

        result = {{
            'model': 'Linear Regression',
            'target': target,
            'features': features,
            'coefficients': coefficients,
            'r_squared': r_squared,
            'r_squared_interpretation': 'Excellent fit' if r_squared > 0.9 else
                                        'Good fit' if r_squared > 0.7 else
                                        'Moderate fit' if r_squared > 0.5 else
                                        'Poor fit',
            'sample_size': len(clean_df),
            'interpretation': {{f: f'A 1-unit increase in {{f}} is associated with a {{beta[i+1]:.4f}} change in {{target}}'
                              for i, f in enumerate(features)}}
        }}
    except Exception as e:
        result = f'Regression failed: {{str(e)}}'
"""

    def _generate_projection_code(self, question: str, schema) -> str:
        """Generate projection/estimation code."""
        numeric_cols = schema.numeric_columns

        if not numeric_cols:
            return "result = 'No numeric columns found for projection'"

        value_col = None
        for col in numeric_cols:
            if col.lower() in question:
                value_col = col
                break

        if not value_col:
            value_col = numeric_cols[0]

        # Extract target value if mentioned
        target = self._extract_target_value(question)

        return f"""
# Projection analysis
import numpy as np

values = df['{value_col}'].dropna().values
if len(values) < 3:
    result = 'Insufficient data for projection'
else:
    # Fit trend
    x = np.arange(len(values))
    slope, intercept = np.polyfit(x, values, 1)

    # Current trajectory
    current_value = values[-1]
    avg_growth = np.mean(np.diff(values))

    # Project forward
    projection_periods = 12  # Default to 12 periods
    future_values = [slope * (len(values) + i) + intercept for i in range(projection_periods)]

    result = {{
        'column': '{value_col}',
        'current_value': float(current_value),
        'trend_slope': float(slope),
        'trend_direction': 'increasing' if slope > 0 else 'decreasing' if slope < 0 else 'stable',
        'average_period_change': float(avg_growth),
        'projections': {{
            'periods': list(range(1, projection_periods + 1)),
            'values': [float(v) for v in future_values]
        }},
        'projection_summary': {{
            'period_1': float(future_values[0]),
            'period_6': float(future_values[5]) if len(future_values) > 5 else None,
            'period_12': float(future_values[11]) if len(future_values) > 11 else None
        }}
    }}
"""

    def _generate_trend_forecast_code(self, question: str, schema) -> str:
        """Generate trend-based forecast code."""
        return self._generate_forecast_code(question, schema)

    def _extract_forecast_periods(self, question: str) -> int:
        """Extract number of forecast periods from question."""
        # Look for patterns like "next 3 months", "5 periods", etc.
        patterns = [
            r"next\s+(\d+)",
            r"(\d+)\s+(?:period|month|week|year|day)",
            r"forecast\s+(\d+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, question)
            if match:
                return int(match.group(1))

        return 6  # Default to 6 periods

    def _extract_target_value(self, question: str) -> float | None:
        """Extract target value from question."""
        patterns = [
            r"reach\s+(\d+(?:\.\d+)?)",
            r"target\s+(?:of\s+)?(\d+(?:\.\d+)?)",
            r"(\d+(?:\.\d+)?)\s+goal",
        ]

        for pattern in patterns:
            match = re.search(pattern, question)
            if match:
                return float(match.group(1))

        return None
