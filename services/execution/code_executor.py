"""
Code executor service.
Executes code safely within the sandbox environment.
Single Responsibility: Only executes code, does not validate or format results.
"""

import io
import logging
import signal
import sys
import threading
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr
from typing import Any, Optional

from exceptions import CodeExecutionError, CodeTimeoutError, CodeValidationError
from interfaces.i_code_executor import ICodeExecutor
from models.analysis_result import ExecutionResult
from services.execution.sandbox import Sandbox

logger = logging.getLogger(__name__)


class TimeoutException(Exception):
    """Exception raised when code execution times out."""
    pass


def timeout_handler(signum: int, frame: Any) -> None:
    """Signal handler for execution timeout."""
    raise TimeoutException("Code execution timed out")


def _is_main_thread() -> bool:
    """Check if we're running in the main thread."""
    return threading.current_thread() is threading.main_thread()


class CodeExecutor(ICodeExecutor):
    """
    Executes Python code in a sandboxed environment.
    Provides timeout enforcement and output capture.
    """

    def __init__(self, sandbox: Sandbox) -> None:
        """
        Initialize the code executor.

        Args:
            sandbox: Sandbox for code validation and safe execution.
        """
        self._sandbox = sandbox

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
            context: Variables to make available during execution.
            timeout: Execution timeout in seconds.

        Returns:
            ExecutionResult containing output, errors, and metadata.
        """
        timeout = timeout or self._sandbox.max_execution_time
        start_time = time.time()

        # Validate code first
        try:
            self._sandbox.validate_code_or_raise(code)
        except CodeValidationError as e:
            return ExecutionResult(
                success=False,
                output=None,
                error_message=str(e),
                error_type="CodeValidationError",
                code_executed=code,
            )

        # Prepare execution environment
        safe_globals = self._sandbox.get_safe_globals(context)
        safe_globals["__builtins__"] = self._sandbox.get_safe_builtins()

        # Capture stdout/stderr
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        result_value = None
        error_message = ""
        error_type = ""
        success = True

        try:
            # Set up timeout (Unix only, main thread only)
            use_signal_timeout = (
                hasattr(signal, "SIGALRM") and _is_main_thread()
            )

            if use_signal_timeout:
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(timeout)

            try:
                with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                    # Execute the code
                    exec(code, safe_globals)

                    # Get the result variable if it exists
                    result_value = safe_globals.get("result", None)

            finally:
                # Cancel alarm if we set one
                if use_signal_timeout:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)

        except TimeoutException:
            success = False
            error_message = f"Execution timed out after {timeout} seconds"
            error_type = "TimeoutError"
            logger.warning(f"Code execution timed out: {code[:100]}...")

        except Exception as e:
            success = False
            error_message = str(e)
            error_type = type(e).__name__
            logger.error(f"Code execution error: {error_type}: {error_message}")
            # Add traceback to stderr
            stderr_capture.write(traceback.format_exc())

        execution_time_ms = (time.time() - start_time) * 1000

        return ExecutionResult(
            success=success,
            output=result_value,
            stdout=stdout_capture.getvalue(),
            stderr=stderr_capture.getvalue(),
            execution_time_ms=execution_time_ms,
            error_message=error_message,
            error_type=error_type,
            code_executed=code,
        )

    def execute_with_retry(
        self,
        code: str,
        context: dict[str, Any],
        max_retries: int = 2,
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        """
        Execute code with automatic retry on certain errors.

        Args:
            code: Python code to execute.
            context: Variables to make available during execution.
            max_retries: Maximum number of retries.
            timeout: Execution timeout in seconds.

        Returns:
            ExecutionResult from the final attempt.
        """
        last_result = None

        for attempt in range(max_retries + 1):
            result = self.execute(code, context, timeout)

            if result.success:
                return result

            last_result = result

            # Don't retry on validation errors or timeouts
            if result.error_type in ("CodeValidationError", "TimeoutError"):
                break

            logger.info(
                f"Execution attempt {attempt + 1} failed: {result.error_message}"
            )

        return last_result

    def validate_code(self, code: str) -> tuple[bool, list[str]]:
        """
        Validate code before execution.

        Args:
            code: Python code to validate.

        Returns:
            Tuple of (is_valid, list of validation errors).
        """
        return self._sandbox.validate_code(code)

    def get_allowed_modules(self) -> list[str]:
        """Get list of modules allowed in code execution."""
        return self._sandbox.allowed_modules

    def execute_expression(
        self,
        expression: str,
        context: dict[str, Any],
    ) -> Any:
        """
        Execute a simple expression and return the result.

        Args:
            expression: Python expression to evaluate.
            context: Variables available during evaluation.

        Returns:
            Result of the expression.

        Raises:
            CodeExecutionError: If execution fails.
        """
        # Wrap expression in assignment
        code = f"result = {expression}"
        result = self.execute(code, context, timeout=5)

        if not result.success:
            raise CodeExecutionError(f"Expression evaluation failed: {result.error_message}")

        return result.output
