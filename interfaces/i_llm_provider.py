"""
Interface for LLM operations.
Responsible for generating text completions using local LLM.
"""

from abc import ABC, abstractmethod
from typing import Optional


class ILLMProvider(ABC):
    """
    Interface for LLM text generation.
    Implementations wrap specific LLM backends (llama-cpp-python, etc.).
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[list[str]] = None,
    ) -> str:
        """
        Generate text completion for the given prompt.

        Args:
            prompt: The input prompt.
            max_tokens: Maximum tokens to generate (overrides default).
            temperature: Sampling temperature (overrides default).
            stop_sequences: Sequences that stop generation.

        Returns:
            Generated text completion.

        Raises:
            LLMError: If generation fails.
        """
        pass

    @abstractmethod
    def generate_code(
        self,
        prompt: str,
        language: str = "python",
    ) -> str:
        """
        Generate code completion with code-specific settings.

        Args:
            prompt: The input prompt describing the code to generate.
            language: Target programming language.

        Returns:
            Generated code as a string.
        """
        pass

    @abstractmethod
    def is_loaded(self) -> bool:
        """
        Check if the model is loaded and ready.

        Returns:
            True if the model is ready for inference.
        """
        pass

    @abstractmethod
    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model metadata (name, context size, etc.).
        """
        pass
