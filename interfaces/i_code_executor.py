"""
Interface for safe code execution.
Responsible for executing generated code in a sandboxed environment.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import pandas as pd

from models.analysis_result import ExecutionResult


class ICodeExecutor(ABC):
    """
    Interface for executing generated code safely.
    Implementations provide sandboxed execution with resource limits.
    """

    @abstractmethod
    def execute(
        self,
        code: str,
        context: dict[str, Any],
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        """
        Execute code in a sandboxed environment.

        Args:
            code: Python code to execute.
            context: Variables to make available during execution (e.g., {'df': dataframe}).
            timeout: Execution timeout in seconds (overrides default).

        Returns:
            ExecutionResult containing output, errors, and execution metadata.

        Raises:
            CodeExecutionError: If execution fails or is blocked.
            TimeoutError: If execution exceeds timeout.
        """
        pass

    @abstractmethod
    def validate_code(self, code: str) -> tuple[bool, list[str]]:
        """
        Validate code before execution.

        Args:
            code: Python code to validate.

        Returns:
            Tuple of (is_valid, list of validation errors/warnings).
        """
        pass

    @abstractmethod
    def get_allowed_modules(self) -> list[str]:
        """
        Get list of modules allowed in code execution.

        Returns:
            List of allowed module names.
        """
        pass
