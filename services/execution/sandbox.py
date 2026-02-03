"""
Sandbox service for restricted code execution.
Provides a safe execution environment with limited capabilities.
Single Responsibility: Only manages sandbox configuration and validation.
"""

import ast
import logging
import math
import statistics
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from config import SandboxConfig
from exceptions import CodeValidationError, SandboxViolationError

logger = logging.getLogger(__name__)


class Sandbox:
    """
    Provides a restricted execution environment for generated code.
    Validates code and provides safe globals/builtins.
    """

    def __init__(self, config: SandboxConfig) -> None:
        """
        Initialize the sandbox.

        Args:
            config: Sandbox configuration.
        """
        self._config = config
        self._allowed_modules = set(config.allowed_modules)
        self._blocked_patterns = config.blocked_patterns

    def validate_code(self, code: str) -> tuple[bool, list[str]]:
        """
        Validate code before execution.

        Args:
            code: Python code to validate.

        Returns:
            Tuple of (is_valid, list of validation errors).
        """
        errors = []

        # Check for blocked patterns
        pattern_errors = self._check_blocked_patterns(code)
        errors.extend(pattern_errors)

        # Try to parse the AST
        ast_errors = self._check_ast_safety(code)
        errors.extend(ast_errors)

        return len(errors) == 0, errors

    def validate_code_or_raise(self, code: str) -> None:
        """
        Validate code and raise exception if invalid.

        Args:
            code: Python code to validate.

        Raises:
            CodeValidationError: If code fails validation.
        """
        is_valid, errors = self.validate_code(code)
        if not is_valid:
            raise CodeValidationError(
                f"Code validation failed: {'; '.join(errors)}", errors
            )

    def _check_blocked_patterns(self, code: str) -> list[str]:
        """
        Check for blocked patterns in code.

        Args:
            code: Code to check.

        Returns:
            List of pattern violation errors.
        """
        errors = []
        code_lower = code.lower()

        for pattern in self._blocked_patterns:
            if pattern.lower() in code_lower:
                errors.append(f"Blocked pattern detected: {pattern}")

        return errors

    def _check_ast_safety(self, code: str) -> list[str]:
        """
        Analyze AST for unsafe operations.

        Args:
            code: Code to analyze.

        Returns:
            List of AST-based validation errors.
        """
        errors = []

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [f"Syntax error: {e}"]

        for node in ast.walk(tree):
            # Check for dangerous function calls
            if isinstance(node, ast.Call):
                error = self._check_call_node(node)
                if error:
                    errors.append(error)

            # Check for attribute access that could be dangerous
            elif isinstance(node, ast.Attribute):
                error = self._check_attribute_node(node)
                if error:
                    errors.append(error)

            # Check for imports
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name not in self._allowed_modules:
                        errors.append(f"Import not allowed: {alias.name}")

            elif isinstance(node, ast.ImportFrom):
                if node.module and not any(
                    node.module.startswith(m) for m in self._allowed_modules
                ):
                    errors.append(f"Import from not allowed: {node.module}")

        return errors

    def _check_call_node(self, node: ast.Call) -> str | None:
        """Check if a function call is safe."""
        dangerous_functions = {
            "eval", "exec", "compile", "open", "input",
            "__import__", "getattr", "setattr", "delattr",
            "globals", "locals", "vars", "dir",
            "breakpoint", "help", "memoryview", "bytearray",
        }

        if isinstance(node.func, ast.Name):
            if node.func.id in dangerous_functions:
                return f"Dangerous function call: {node.func.id}"
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr in dangerous_functions:
                return f"Dangerous method call: {node.func.attr}"

        return None

    def _check_attribute_node(self, node: ast.Attribute) -> str | None:
        """Check if attribute access is safe."""
        dangerous_attrs = {
            "__class__", "__bases__", "__subclasses__", "__mro__",
            "__code__", "__globals__", "__builtins__", "__dict__",
            "__func__", "__self__", "__call__",
        }

        if node.attr in dangerous_attrs:
            return f"Dangerous attribute access: {node.attr}"

        return None

    def get_safe_globals(self, context: dict[str, Any] | None = None) -> dict:
        """
        Get safe globals for code execution.

        Args:
            context: Additional context variables to include.

        Returns:
            Dictionary of safe globals.
        """
        safe_globals = {
            # Built-in types (safe subset)
            "True": True,
            "False": False,
            "None": None,
            "int": int,
            "float": float,
            "str": str,
            "bool": bool,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "frozenset": frozenset,
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "sorted": sorted,
            "reversed": reversed,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "round": round,
            "all": all,
            "any": any,
            "isinstance": isinstance,
            "type": type,
            "print": self._safe_print,  # Replace with safe version
            # Modules
            "pd": pd,
            "pandas": pd,
            "np": np,
            "numpy": np,
            "math": math,
            "statistics": statistics,
            "datetime": datetime,
            "timedelta": timedelta,
        }

        # Add context variables
        if context:
            safe_globals.update(context)

        return safe_globals

    def get_safe_builtins(self) -> dict:
        """
        Get restricted builtins for code execution.

        Returns:
            Dictionary of safe builtins.
        """
        return {
            "True": True,
            "False": False,
            "None": None,
            "__build_class__": __builtins__["__build_class__"]
            if isinstance(__builtins__, dict)
            else __builtins__.__build_class__,
            "ArithmeticError": ArithmeticError,
            "AssertionError": AssertionError,
            "AttributeError": AttributeError,
            "Exception": Exception,
            "IndexError": IndexError,
            "KeyError": KeyError,
            "NameError": NameError,
            "StopIteration": StopIteration,
            "TypeError": TypeError,
            "ValueError": ValueError,
            "ZeroDivisionError": ZeroDivisionError,
        }

    def _safe_print(self, *args, **kwargs) -> None:
        """Safe print function that does nothing."""
        # Suppress print statements
        pass

    @property
    def max_execution_time(self) -> int:
        """Get maximum execution time in seconds."""
        return self._config.max_execution_time

    @property
    def max_memory_mb(self) -> int:
        """Get maximum memory in MB."""
        return self._config.max_memory_mb

    @property
    def allowed_modules(self) -> list[str]:
        """Get list of allowed modules."""
        return list(self._allowed_modules)
