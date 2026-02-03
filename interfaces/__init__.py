"""
Interfaces module - Abstract base classes following Interface Segregation Principle.
All service implementations depend on these abstractions, not concrete implementations.
"""

from interfaces.i_data_loader import IDataLoader
from interfaces.i_schema_provider import ISchemaProvider
from interfaces.i_llm_provider import ILLMProvider
from interfaces.i_code_executor import ICodeExecutor
from interfaces.i_analyzer import IAnalyzer
from interfaces.i_question_classifier import IQuestionClassifier
from interfaces.i_explanation_generator import IExplanationGenerator

__all__ = [
    "IDataLoader",
    "ISchemaProvider",
    "ILLMProvider",
    "ICodeExecutor",
    "IAnalyzer",
    "IQuestionClassifier",
    "IExplanationGenerator",
]
