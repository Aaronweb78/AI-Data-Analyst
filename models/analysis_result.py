"""
Analysis result models representing the output of data analysis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from models.question_type import QuestionType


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
    if isinstance(obj, pd.Series):
        return [_convert_to_json_serializable(item) for item in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return _convert_to_json_serializable(obj.to_dict(orient='records'))
    try:
        if pd.isna(obj):
            return None
    except (ValueError, TypeError):
        pass
    return obj


@dataclass
class ExecutionResult:
    """
    Result of code execution in the sandbox.
    """

    success: bool
    output: Any  # The result value from execution
    stdout: str = ""
    stderr: str = ""
    execution_time_ms: float = 0.0
    error_message: str = ""
    error_type: str = ""
    code_executed: str = ""

    @property
    def has_error(self) -> bool:
        """Check if execution had an error."""
        return not self.success or bool(self.error_message)

    @property
    def output_type(self) -> str:
        """Get the type of the output."""
        return type(self.output).__name__ if self.output is not None else "None"

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        output_value = _convert_to_json_serializable(self.output)

        return {
            "success": self.success,
            "output": output_value,
            "output_type": self.output_type,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "execution_time_ms": float(self.execution_time_ms),
            "error_message": self.error_message,
            "error_type": self.error_type,
        }


@dataclass
class Explanation:
    """
    Human-readable explanation of analysis results.
    """

    answer: str  # Direct answer to the question
    reasoning: str  # Methodology and steps taken
    assumptions: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    confidence: float = 0.0  # 0.0 to 1.0
    follow_up_suggestions: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate confidence is in valid range."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")

    @property
    def confidence_level(self) -> str:
        """Get a textual confidence level."""
        if self.confidence >= 0.9:
            return "Very High"
        elif self.confidence >= 0.75:
            return "High"
        elif self.confidence >= 0.5:
            return "Medium"
        elif self.confidence >= 0.25:
            return "Low"
        return "Very Low"

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "answer": self.answer,
            "reasoning": self.reasoning,
            "assumptions": self.assumptions,
            "caveats": self.caveats,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "follow_up_suggestions": self.follow_up_suggestions,
        }


@dataclass
class Visualization:
    """
    Specification for a visualization.
    """

    chart_type: str  # 'bar', 'line', 'pie', 'scatter', 'histogram'
    title: str
    data: dict[str, Any]  # Data for the chart
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "chart_type": self.chart_type,
            "title": self.title,
            "data": _convert_to_json_serializable(self.data),
            "options": _convert_to_json_serializable(self.options),
        }


@dataclass
class AnalysisResult:
    """
    Complete result of a data analysis operation.
    """

    request_id: str
    question: str
    question_type: QuestionType
    success: bool
    execution_result: ExecutionResult
    explanation: Optional[Explanation] = None
    visualizations: list[Visualization] = field(default_factory=list)
    raw_data: Optional[dict] = None  # Raw result data for further processing
    generated_code: str = ""
    analyzer_used: str = ""
    processing_time_ms: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_visualization(self) -> bool:
        """Check if result has visualizations."""
        return len(self.visualizations) > 0

    @property
    def answer(self) -> str:
        """Get the main answer from the explanation."""
        if self.explanation:
            return self.explanation.answer
        return ""

    @property
    def confidence(self) -> float:
        """Get the confidence from the explanation."""
        if self.explanation:
            return self.explanation.confidence
        return 0.0

    def add_visualization(
        self,
        chart_type: str,
        title: str,
        data: dict,
        options: Optional[dict] = None,
    ) -> None:
        """
        Add a visualization to the result.

        Args:
            chart_type: Type of chart.
            title: Chart title.
            data: Chart data.
            options: Optional chart options.
        """
        viz = Visualization(
            chart_type=chart_type,
            title=title,
            data=data,
            options=options or {},
        )
        self.visualizations.append(viz)

    def to_dict(self) -> dict:
        """Convert to dictionary representation for API response."""
        return {
            "request_id": self.request_id,
            "question": self.question,
            "question_type": self.question_type.value,
            "success": self.success,
            "answer": self.answer,
            "execution": self.execution_result.to_dict(),
            "explanation": self.explanation.to_dict() if self.explanation else None,
            "visualizations": [v.to_dict() for v in self.visualizations],
            "generated_code": self.generated_code,
            "analyzer_used": self.analyzer_used,
            "processing_time_ms": float(self.processing_time_ms),
            "created_at": self.created_at.isoformat(),
            "metadata": _convert_to_json_serializable(self.metadata),
        }

    def to_api_response(self) -> dict:
        """Format for API response."""
        return {
            "success": self.success,
            "data": {
                "answer": self.answer,
                "reasoning": self.explanation.reasoning if self.explanation else "",
                "confidence": float(self.confidence),
                "methodology": self.analyzer_used,
                "visualizations": [v.to_dict() for v in self.visualizations],
                "follow_up_suggestions": (
                    self.explanation.follow_up_suggestions if self.explanation else []
                ),
            },
            "metadata": {
                "request_id": self.request_id,
                "question_type": self.question_type.value,
                "execution_time_ms": float(self.processing_time_ms),
                "analyzer_used": self.analyzer_used,
            },
        }
