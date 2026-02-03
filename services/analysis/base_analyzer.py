"""
Base analyzer class.
Abstract base class for all analyzers, following Open/Closed Principle.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional

from interfaces.i_analyzer import IAnalyzer
from models.analysis_request import AnalysisRequest
from models.analysis_result import AnalysisResult, ExecutionResult
from models.question_type import QuestionType
from services.execution.code_executor import CodeExecutor
from services.execution.result_formatter import ResultFormatter
from services.llm.llm_provider import LLMProvider
from services.llm.prompt_builder import PromptBuilder
from services.llm.response_parser import ResponseParser

logger = logging.getLogger(__name__)


class BaseAnalyzer(IAnalyzer, ABC):
    """
    Abstract base class for all analyzers.
    Provides common functionality for code generation and execution.
    Subclasses implement specific analysis types.
    """

    def __init__(
        self,
        llm_provider: LLMProvider,
        prompt_builder: PromptBuilder,
        response_parser: ResponseParser,
        code_executor: CodeExecutor,
        result_formatter: ResultFormatter,
    ) -> None:
        """
        Initialize the base analyzer.

        Args:
            llm_provider: LLM provider for code generation.
            prompt_builder: Prompt builder for creating LLM prompts.
            response_parser: Parser for LLM responses.
            code_executor: Executor for running generated code.
            result_formatter: Formatter for execution results.
        """
        self._llm_provider = llm_provider
        self._prompt_builder = prompt_builder
        self._response_parser = response_parser
        self._code_executor = code_executor
        self._result_formatter = result_formatter

    def analyze(self, request: AnalysisRequest) -> AnalysisResult:
        """
        Perform the analysis by generating and executing code.

        Args:
            request: The analysis request.

        Returns:
            AnalysisResult containing the results.
        """
        start_time = time.time()

        logger.info(
            f"Starting {self.get_analyzer_name()} analysis for: {request.question[:50]}..."
        )

        # Generate code using LLM
        code = self._generate_code(request)

        if not code:
            return self._create_error_result(
                request,
                "Failed to generate analysis code",
                start_time,
            )

        logger.debug(f"Generated code:\n{code}")

        # Execute the code
        context = {"df": request.data}
        execution_result = self._code_executor.execute(code, context)

        # Create analysis result
        result = self._create_result(
            request,
            code,
            execution_result,
            start_time,
        )

        # Add visualization if appropriate
        if execution_result.success and execution_result.output is not None:
            viz = self._result_formatter.suggest_visualization(
                execution_result.output,
                request.question_type.value if request.question_type else "",
            )
            if viz:
                result.visualizations.append(viz)

        processing_time_ms = (time.time() - start_time) * 1000
        result.processing_time_ms = processing_time_ms

        logger.info(
            f"Analysis complete: success={result.success}, "
            f"time={processing_time_ms:.0f}ms"
        )

        return result

    @abstractmethod
    def _generate_code(self, request: AnalysisRequest) -> str:
        """
        Generate analysis code using the LLM.

        Args:
            request: The analysis request.

        Returns:
            Generated Python code.
        """
        pass

    @abstractmethod
    def get_supported_question_types(self) -> list[QuestionType]:
        """Get list of question types this analyzer supports."""
        pass

    @abstractmethod
    def get_analyzer_name(self) -> str:
        """Get the name of this analyzer."""
        pass

    @abstractmethod
    def get_capabilities(self) -> list[str]:
        """Get list of capabilities this analyzer provides."""
        pass

    def can_handle(self, request: AnalysisRequest) -> bool:
        """Check if this analyzer can handle the request."""
        if request.question_type is None:
            return False
        return request.question_type in self.get_supported_question_types()

    def _create_result(
        self,
        request: AnalysisRequest,
        code: str,
        execution_result: ExecutionResult,
        start_time: float,
    ) -> AnalysisResult:
        """
        Create an AnalysisResult from execution results.

        Args:
            request: The original request.
            code: The generated code.
            execution_result: Result of code execution.
            start_time: When analysis started.

        Returns:
            AnalysisResult object.
        """
        # Format raw data if successful
        raw_data = None
        if execution_result.success and execution_result.output is not None:
            raw_data = self._result_formatter.format_result(execution_result.output)

        return AnalysisResult(
            request_id=request.request_id,
            question=request.question,
            question_type=request.question_type or QuestionType.DESCRIPTIVE,
            success=execution_result.success,
            execution_result=execution_result,
            raw_data=raw_data,
            generated_code=code,
            analyzer_used=self.get_analyzer_name(),
            processing_time_ms=(time.time() - start_time) * 1000,
        )

    def _create_error_result(
        self,
        request: AnalysisRequest,
        error_message: str,
        start_time: float,
    ) -> AnalysisResult:
        """
        Create an error AnalysisResult.

        Args:
            request: The original request.
            error_message: Description of the error.
            start_time: When analysis started.

        Returns:
            AnalysisResult indicating failure.
        """
        execution_result = ExecutionResult(
            success=False,
            output=None,
            error_message=error_message,
            error_type="AnalysisError",
        )

        return AnalysisResult(
            request_id=request.request_id,
            question=request.question,
            question_type=request.question_type or QuestionType.DESCRIPTIVE,
            success=False,
            execution_result=execution_result,
            analyzer_used=self.get_analyzer_name(),
            processing_time_ms=(time.time() - start_time) * 1000,
        )

    def _generate_with_llm(self, prompt: str) -> str:
        """
        Generate text using the LLM.

        Args:
            prompt: The prompt to send to the LLM.

        Returns:
            Generated text.
        """
        if not self._llm_provider.is_loaded():
            logger.warning("LLM not loaded, using fallback code generation")
            return ""

        try:
            response = self._llm_provider.generate(
                prompt,
                stop_sequences=["```\n", "<|im_end|>"],
            )
            return self._response_parser.parse_code_response(response)
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return ""
