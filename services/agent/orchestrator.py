"""
Orchestrator service.
Coordinates the entire analysis workflow from question to answer.
"""

import logging
import time
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from exceptions import AnalysisError, NoSuitableAnalyzerError
from models.analysis_request import AnalysisRequest
from models.analysis_result import AnalysisResult, Explanation
from models.data_schema import DataSchema
from services.agent.context_builder import ContextBuilder
from services.agent.explanation_generator import ExplanationGenerator
from services.agent.question_classifier import QuestionClassifier
from services.analysis.analyzer_factory import AnalyzerFactory
from services.data.data_loader import DataLoader
from services.data.schema_extractor import SchemaExtractor

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Orchestrates the complete analysis workflow.
    Coordinates between classifier, analyzers, and explanation generator.
    """

    def __init__(
        self,
        question_classifier: QuestionClassifier,
        analyzer_factory: AnalyzerFactory,
        context_builder: ContextBuilder,
        explanation_generator: ExplanationGenerator,
        data_loader: DataLoader,
        schema_extractor: SchemaExtractor,
    ) -> None:
        """
        Initialize the orchestrator.

        Args:
            question_classifier: Classifier for determining question type.
            analyzer_factory: Factory for selecting analyzers.
            context_builder: Builder for LLM context.
            explanation_generator: Generator for explanations.
            data_loader: Loader for data files.
            schema_extractor: Extractor for schema information.
        """
        self._question_classifier = question_classifier
        self._analyzer_factory = analyzer_factory
        self._context_builder = context_builder
        self._explanation_generator = explanation_generator
        self._data_loader = data_loader
        self._schema_extractor = schema_extractor

        # Cache for loaded data and schemas
        self._data_cache: dict[str, pd.DataFrame] = {}
        self._schema_cache: dict[str, DataSchema] = {}

    def analyze(
        self,
        question: str,
        data: Optional[pd.DataFrame] = None,
        data_path: Optional[Union[str, Path]] = None,
        data_id: Optional[str] = None,
    ) -> AnalysisResult:
        """
        Perform complete analysis workflow.

        Args:
            question: The user's question.
            data: DataFrame to analyze (optional if data_path or data_id provided).
            data_path: Path to data file (optional).
            data_id: ID of cached data (optional).

        Returns:
            AnalysisResult with answer, explanation, and metadata.

        Raises:
            AnalysisError: If analysis fails.
        """
        start_time = time.time()
        logger.info(f"Starting analysis for: {question[:100]}...")

        try:
            # 1. Get the data
            df, schema = self._get_data_and_schema(data, data_path, data_id)

            # 2. Build context
            schema_context = self._context_builder.build_context(df, schema, question)

            # 3. Classify the question
            classification = self._question_classifier.classify(
                question, schema_context
            )
            logger.info(
                f"Question classified as: {classification.question_type.value} "
                f"(confidence: {classification.confidence:.2f})"
            )

            # 4. Create analysis request
            request = AnalysisRequest(
                question=question,
                data=df,
                schema=schema,
                question_type=classification.question_type,
                context={"classification": classification.to_dict() if hasattr(classification, 'to_dict') else {}},
            )

            # 5. Get appropriate analyzer
            try:
                analyzer = self._analyzer_factory.get_analyzer(request)
            except NoSuitableAnalyzerError as e:
                logger.warning(f"No suitable analyzer: {e}")
                # Fall back to descriptive analyzer
                from models.question_type import QuestionType
                request = request.with_question_type(QuestionType.DESCRIPTIVE)
                analyzer = self._analyzer_factory.get_analyzer(request)

            # 6. Perform analysis
            result = analyzer.analyze(request)

            # 7. Generate explanation
            if result.success:
                explanation = self._explanation_generator.generate_explanation(
                    question, result, schema_context
                )
                result.explanation = explanation

            # 8. Update timing
            result.processing_time_ms = (time.time() - start_time) * 1000

            logger.info(
                f"Analysis complete: success={result.success}, "
                f"time={result.processing_time_ms:.0f}ms"
            )

            return result

        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            raise AnalysisError(f"Analysis failed: {str(e)}")

    def _get_data_and_schema(
        self,
        data: Optional[pd.DataFrame],
        data_path: Optional[Union[str, Path]],
        data_id: Optional[str],
    ) -> tuple[pd.DataFrame, DataSchema]:
        """
        Get data and schema from various sources.

        Returns:
            Tuple of (DataFrame, DataSchema).
        """
        if data is not None:
            # Use provided DataFrame
            schema = self._schema_extractor.extract_schema(data, "provided_data")
            return data, schema

        if data_id and data_id in self._data_cache:
            # Use cached data
            df = self._data_cache[data_id]
            schema = self._schema_cache.get(data_id)
            if schema is None:
                schema = self._schema_extractor.extract_schema(df, data_id)
                self._schema_cache[data_id] = schema
            return df, schema

        if data_path:
            # Load from file
            data_path = Path(data_path)
            cache_key = str(data_path)

            if cache_key in self._data_cache:
                df = self._data_cache[cache_key]
                schema = self._schema_cache[cache_key]
            else:
                df = self._data_loader.load(data_path)
                schema = self._schema_extractor.extract_schema(df, data_path.name)
                self._data_cache[cache_key] = df
                self._schema_cache[cache_key] = schema

            return df, schema

        raise AnalysisError("No data provided. Please provide data, data_path, or data_id.")

    def load_data(
        self,
        file_path: Union[str, Path],
        data_id: Optional[str] = None,
    ) -> tuple[str, DataSchema]:
        """
        Load data from a file and cache it.

        Args:
            file_path: Path to the data file.
            data_id: Optional ID for the cached data.

        Returns:
            Tuple of (data_id, DataSchema).
        """
        file_path = Path(file_path)
        data_id = data_id or str(file_path)

        df = self._data_loader.load(file_path)
        schema = self._schema_extractor.extract_schema(df, file_path.name)

        self._data_cache[data_id] = df
        self._schema_cache[data_id] = schema

        logger.info(f"Loaded data: {data_id} ({len(df)} rows, {len(df.columns)} columns)")

        return data_id, schema

    def get_schema(self, data_id: str) -> Optional[DataSchema]:
        """Get cached schema by data ID."""
        return self._schema_cache.get(data_id)

    def get_data(self, data_id: str) -> Optional[pd.DataFrame]:
        """Get cached data by data ID."""
        return self._data_cache.get(data_id)

    def clear_cache(self, data_id: Optional[str] = None) -> None:
        """
        Clear cached data.

        Args:
            data_id: Specific data ID to clear. If None, clears all.
        """
        if data_id:
            self._data_cache.pop(data_id, None)
            self._schema_cache.pop(data_id, None)
            logger.info(f"Cleared cache for: {data_id}")
        else:
            self._data_cache.clear()
            self._schema_cache.clear()
            logger.info("Cleared all cached data")

    def list_cached_data(self) -> list[dict]:
        """List all cached datasets."""
        return [
            {
                "data_id": data_id,
                "row_count": len(df),
                "column_count": len(df.columns),
            }
            for data_id, df in self._data_cache.items()
        ]

    def get_analyzer_capabilities(self) -> list[dict]:
        """Get information about available analyzers."""
        return self._analyzer_factory.get_analyzer_info()
