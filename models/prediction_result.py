"""
Prediction result model for forecasting and ML predictions.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd


def _convert_to_json_serializable(obj: Any) -> Any:
    """
    Convert numpy/pandas types to JSON-serializable Python types.

    Args:
        obj: Any object that may contain numpy/pandas types.

    Returns:
        JSON-serializable version of the object.
    """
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
        return [_convert_to_json_serializable(item) for item in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return str(obj)
    try:
        if pd.isna(obj):
            return None
    except (ValueError, TypeError):
        pass
    return obj


@dataclass
class PredictionInterval:
    """
    Confidence interval for a prediction.
    """

    lower: float
    upper: float
    confidence_level: float  # e.g., 0.95 for 95% confidence

    def contains(self, value: float) -> bool:
        """Check if a value falls within the interval."""
        return self.lower <= value <= self.upper

    @property
    def width(self) -> float:
        """Get the width of the interval."""
        return self.upper - self.lower

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "lower": float(self.lower),
            "upper": float(self.upper),
            "confidence_level": float(self.confidence_level),
            "width": float(self.width),
        }


@dataclass
class PredictionPoint:
    """
    A single prediction point (e.g., for time series forecasting).
    """

    index: Any  # Could be date, integer, or other index type
    predicted_value: float
    interval: Optional[PredictionInterval] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        result = {
            "index": str(self.index),
            "predicted_value": float(self.predicted_value),
            "metadata": _convert_to_json_serializable(self.metadata),
        }
        if self.interval:
            result["interval"] = self.interval.to_dict()
        return result


@dataclass
class ModelMetrics:
    """
    Metrics for evaluating prediction model quality.
    """

    r_squared: Optional[float] = None
    mse: Optional[float] = None  # Mean Squared Error
    rmse: Optional[float] = None  # Root Mean Squared Error
    mae: Optional[float] = None  # Mean Absolute Error
    mape: Optional[float] = None  # Mean Absolute Percentage Error
    aic: Optional[float] = None  # Akaike Information Criterion
    bic: Optional[float] = None  # Bayesian Information Criterion
    additional_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def quality_assessment(self) -> str:
        """Get a textual assessment of model quality based on R-squared."""
        if self.r_squared is None:
            return "Unknown"
        if self.r_squared >= 0.9:
            return "Excellent"
        elif self.r_squared >= 0.75:
            return "Good"
        elif self.r_squared >= 0.5:
            return "Moderate"
        elif self.r_squared >= 0.25:
            return "Weak"
        return "Poor"

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        result = {
            "r_squared": float(self.r_squared) if self.r_squared is not None else None,
            "mse": float(self.mse) if self.mse is not None else None,
            "rmse": float(self.rmse) if self.rmse is not None else None,
            "mae": float(self.mae) if self.mae is not None else None,
            "mape": float(self.mape) if self.mape is not None else None,
            "aic": float(self.aic) if self.aic is not None else None,
            "bic": float(self.bic) if self.bic is not None else None,
            "quality_assessment": self.quality_assessment,
        }
        result.update(_convert_to_json_serializable(self.additional_metrics))
        return result


@dataclass
class PredictionResult:
    """
    Complete result of a predictive analysis.
    """

    model_type: str  # e.g., 'linear_regression', 'arima', 'holt_winters'
    target_variable: str
    predictions: list[PredictionPoint] = field(default_factory=list)
    metrics: Optional[ModelMetrics] = None
    feature_importance: dict[str, float] = field(default_factory=dict)
    model_parameters: dict[str, Any] = field(default_factory=dict)
    training_period: Optional[tuple[Any, Any]] = None  # (start, end)
    forecast_period: Optional[tuple[Any, Any]] = None  # (start, end)
    confidence_level: float = 0.95
    warnings: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)

    @property
    def prediction_count(self) -> int:
        """Get the number of predictions."""
        return len(self.predictions)

    @property
    def predicted_values(self) -> list[float]:
        """Get list of predicted values."""
        return [p.predicted_value for p in self.predictions]

    @property
    def has_confidence_intervals(self) -> bool:
        """Check if predictions include confidence intervals."""
        return any(p.interval is not None for p in self.predictions)

    def get_prediction_at_index(self, index: Any) -> Optional[PredictionPoint]:
        """
        Get prediction at a specific index.

        Args:
            index: The index to look up.

        Returns:
            PredictionPoint if found, None otherwise.
        """
        for pred in self.predictions:
            if pred.index == index:
                return pred
        return None

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "model_type": self.model_type,
            "target_variable": self.target_variable,
            "predictions": [p.to_dict() for p in self.predictions],
            "prediction_count": int(self.prediction_count),
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "feature_importance": _convert_to_json_serializable(self.feature_importance),
            "model_parameters": _convert_to_json_serializable(self.model_parameters),
            "training_period": (
                [str(self.training_period[0]), str(self.training_period[1])]
                if self.training_period
                else None
            ),
            "forecast_period": (
                [str(self.forecast_period[0]), str(self.forecast_period[1])]
                if self.forecast_period
                else None
            ),
            "confidence_level": float(self.confidence_level),
            "warnings": self.warnings,
            "created_at": self.created_at.isoformat(),
        }

    def get_summary(self) -> str:
        """Get a text summary of the prediction result."""
        lines = [
            f"Prediction Model: {self.model_type}",
            f"Target Variable: {self.target_variable}",
            f"Number of Predictions: {self.prediction_count}",
        ]

        if self.metrics:
            lines.append(f"Model Quality: {self.metrics.quality_assessment}")
            if self.metrics.r_squared is not None:
                lines.append(f"R-squared: {self.metrics.r_squared:.4f}")

        if self.warnings:
            lines.append(f"Warnings: {', '.join(self.warnings)}")

        return "\n".join(lines)
