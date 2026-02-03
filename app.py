"""
Application entry point and Dependency Injection container.
This is the composition root where all dependencies are wired together.
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from flask import Flask

from config import Config, get_config


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy and pandas types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, np.datetime64)):
            return str(obj)
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        try:
            if pd.isna(obj):
                return None
        except (ValueError, TypeError):
            pass
        return super().default(obj)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class Container:
    """
    Dependency Injection Container.
    This is the composition root where all services are instantiated and wired together.
    Following DIP - high-level modules depend on abstractions, not concretions.
    """

    def __init__(self, config: Config) -> None:
        """
        Initialize the container with all services.

        Args:
            config: Application configuration.
        """
        self.config = config
        self._initialized = False
        self._llm_loaded = False

        # Service instances (lazy initialization)
        self._file_validator: Optional["FileValidator"] = None
        self._data_loader: Optional["DataLoader"] = None
        self._schema_extractor: Optional["SchemaExtractor"] = None
        self._data_preprocessor: Optional["DataPreprocessor"] = None

        self._llm_provider: Optional["LLMProvider"] = None
        self._prompt_builder: Optional["PromptBuilder"] = None
        self._response_parser: Optional["ResponseParser"] = None

        self._sandbox: Optional["Sandbox"] = None
        self._code_executor: Optional["CodeExecutor"] = None
        self._result_formatter: Optional["ResultFormatter"] = None

        self._descriptive_analyzer: Optional["DescriptiveAnalyzer"] = None
        self._diagnostic_analyzer: Optional["DiagnosticAnalyzer"] = None
        self._predictive_analyzer: Optional["PredictiveAnalyzer"] = None
        self._analyzer_factory: Optional["AnalyzerFactory"] = None

        self._question_classifier: Optional["QuestionClassifier"] = None
        self._context_builder: Optional["ContextBuilder"] = None
        self._explanation_generator: Optional["ExplanationGenerator"] = None
        self._orchestrator: Optional["Orchestrator"] = None

        self._request_validator: Optional["RequestValidator"] = None
        self._response_builder: Optional["ResponseBuilder"] = None

    def initialize(self, load_llm: bool = True) -> None:
        """
        Initialize all services.

        Args:
            load_llm: Whether to load the LLM model (can be skipped for testing).
        """
        if self._initialized:
            logger.warning("Container already initialized")
            return

        logger.info("Initializing service container...")

        # Import services here to avoid circular imports
        from services.data.file_validator import FileValidator
        from services.data.data_loader import DataLoader
        from services.data.schema_extractor import SchemaExtractor
        from services.data.data_preprocessor import DataPreprocessor

        from services.llm.llm_provider import LLMProvider
        from services.llm.prompt_builder import PromptBuilder
        from services.llm.response_parser import ResponseParser

        from services.execution.sandbox import Sandbox
        from services.execution.code_executor import CodeExecutor
        from services.execution.result_formatter import ResultFormatter

        from services.analysis.descriptive_analyzer import DescriptiveAnalyzer
        from services.analysis.diagnostic_analyzer import DiagnosticAnalyzer
        from services.analysis.predictive_analyzer import PredictiveAnalyzer
        from services.analysis.analyzer_factory import AnalyzerFactory

        from services.agent.question_classifier import QuestionClassifier
        from services.agent.context_builder import ContextBuilder
        from services.agent.explanation_generator import ExplanationGenerator
        from services.agent.orchestrator import Orchestrator

        from services.api.request_validator import RequestValidator
        from services.api.response_builder import ResponseBuilder

        # Initialize data services
        logger.info("Initializing data services...")
        self._file_validator = FileValidator(self.config.data)
        self._data_loader = DataLoader(self._file_validator, self.config.data)
        self._schema_extractor = SchemaExtractor(self.config.data)
        self._data_preprocessor = DataPreprocessor()

        # Initialize LLM services
        logger.info("Initializing LLM services...")
        self._prompt_builder = PromptBuilder()
        self._response_parser = ResponseParser()

        if load_llm:
            model_path = self.config.model_path
            if model_path.exists():
                logger.info(f"Loading LLM from {model_path}...")
                self._llm_provider = LLMProvider(self.config.llm)
                self._llm_provider.load_model()
                self._llm_loaded = True
            else:
                logger.warning(f"LLM model not found at {model_path}")
                self._llm_provider = LLMProvider(self.config.llm)
        else:
            self._llm_provider = LLMProvider(self.config.llm)

        # Initialize execution services
        logger.info("Initializing execution services...")
        self._sandbox = Sandbox(self.config.sandbox)
        self._code_executor = CodeExecutor(self._sandbox)
        self._result_formatter = ResultFormatter()

        # Initialize analyzers
        logger.info("Initializing analyzers...")
        self._descriptive_analyzer = DescriptiveAnalyzer(
            self._llm_provider,
            self._prompt_builder,
            self._response_parser,
            self._code_executor,
            self._result_formatter,
        )
        self._diagnostic_analyzer = DiagnosticAnalyzer(
            self._llm_provider,
            self._prompt_builder,
            self._response_parser,
            self._code_executor,
            self._result_formatter,
        )
        self._predictive_analyzer = PredictiveAnalyzer(
            self._llm_provider,
            self._prompt_builder,
            self._response_parser,
            self._code_executor,
            self._result_formatter,
        )

        # Initialize analyzer factory
        self._analyzer_factory = AnalyzerFactory([
            self._descriptive_analyzer,
            self._diagnostic_analyzer,
            self._predictive_analyzer,
        ])

        # Initialize agent services
        logger.info("Initializing agent services...")
        self._question_classifier = QuestionClassifier(
            self._llm_provider,
            self._prompt_builder,
            self._response_parser,
        )
        self._context_builder = ContextBuilder(self._schema_extractor)
        self._explanation_generator = ExplanationGenerator(
            self._llm_provider,
            self._prompt_builder,
            self._response_parser,
        )
        self._orchestrator = Orchestrator(
            self._question_classifier,
            self._analyzer_factory,
            self._context_builder,
            self._explanation_generator,
            self._data_loader,
            self._schema_extractor,
        )

        # Initialize API services
        logger.info("Initializing API services...")
        self._request_validator = RequestValidator(self.config.data)
        self._response_builder = ResponseBuilder()

        self._initialized = True
        logger.info("Container initialization complete")

    # Property accessors for services
    @property
    def file_validator(self) -> "FileValidator":
        self._ensure_initialized()
        return self._file_validator

    @property
    def data_loader(self) -> "DataLoader":
        self._ensure_initialized()
        return self._data_loader

    @property
    def schema_extractor(self) -> "SchemaExtractor":
        self._ensure_initialized()
        return self._schema_extractor

    @property
    def data_preprocessor(self) -> "DataPreprocessor":
        self._ensure_initialized()
        return self._data_preprocessor

    @property
    def llm_provider(self) -> "LLMProvider":
        self._ensure_initialized()
        return self._llm_provider

    @property
    def prompt_builder(self) -> "PromptBuilder":
        self._ensure_initialized()
        return self._prompt_builder

    @property
    def response_parser(self) -> "ResponseParser":
        self._ensure_initialized()
        return self._response_parser

    @property
    def sandbox(self) -> "Sandbox":
        self._ensure_initialized()
        return self._sandbox

    @property
    def code_executor(self) -> "CodeExecutor":
        self._ensure_initialized()
        return self._code_executor

    @property
    def result_formatter(self) -> "ResultFormatter":
        self._ensure_initialized()
        return self._result_formatter

    @property
    def analyzer_factory(self) -> "AnalyzerFactory":
        self._ensure_initialized()
        return self._analyzer_factory

    @property
    def question_classifier(self) -> "QuestionClassifier":
        self._ensure_initialized()
        return self._question_classifier

    @property
    def orchestrator(self) -> "Orchestrator":
        self._ensure_initialized()
        return self._orchestrator

    @property
    def request_validator(self) -> "RequestValidator":
        self._ensure_initialized()
        return self._request_validator

    @property
    def response_builder(self) -> "ResponseBuilder":
        self._ensure_initialized()
        return self._response_builder

    @property
    def is_llm_loaded(self) -> bool:
        return self._llm_loaded

    def _ensure_initialized(self) -> None:
        """Ensure the container is initialized before accessing services."""
        if not self._initialized:
            raise RuntimeError("Container not initialized. Call initialize() first.")


# Global container instance
_container: Optional[Container] = None


def get_container() -> Container:
    """Get the global container instance."""
    global _container
    if _container is None:
        _container = Container(get_config())
    return _container


def create_app(config: Optional[Config] = None, load_llm: bool = True) -> Flask:
    """
    Create and configure the Flask application.

    Args:
        config: Optional configuration override.
        load_llm: Whether to load the LLM model.

    Returns:
        Configured Flask application.
    """
    if config is None:
        config = get_config()

    # Create Flask app
    app = Flask(
        __name__,
        static_folder="static",
        static_url_path="/static",
    )

    # Use custom JSON encoder for numpy/pandas types
    app.json_encoder = NumpyJSONEncoder

    # Configure Flask
    app.config["SECRET_KEY"] = config.api.secret_key
    app.config["MAX_CONTENT_LENGTH"] = config.api.max_content_length_mb * 1024 * 1024

    # Initialize container
    global _container
    _container = Container(config)
    _container.initialize(load_llm=load_llm)

    # Store container in app context
    app.container = _container

    # Register blueprints
    from services.api.routes import api_bp
    app.register_blueprint(api_bp, url_prefix="/api")

    # Register error handlers
    from services.api.error_handlers import register_error_handlers
    register_error_handlers(app)

    # Register index route
    @app.route("/")
    def index():
        return app.send_static_file("index.html")

    logger.info(f"Application created. LLM loaded: {_container.is_llm_loaded}")
    return app


def main() -> None:
    """Main entry point for running the application."""
    config = get_config()
    app = create_app(config)

    logger.info(f"Starting server on {config.api.host}:{config.api.port}")
    app.run(
        host=config.api.host,
        port=config.api.port,
        debug=config.api.debug,
    )


if __name__ == "__main__":
    main()
