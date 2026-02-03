"""
LLM provider service.
Wraps llama-cpp-python for local LLM inference.
Single Responsibility: Only handles LLM loading and text generation.
"""

import logging
from pathlib import Path
from typing import Optional

from config import LLMConfig
from exceptions import LLMError, LLMNotLoadedError, LLMGenerationError
from interfaces.i_llm_provider import ILLMProvider

logger = logging.getLogger(__name__)


class LLMProvider(ILLMProvider):
    """
    Provides LLM text generation capabilities using llama-cpp-python.
    Optimized for Qwen2.5-Coder-7B-Instruct with RTX 4060 (8GB VRAM).
    """

    def __init__(self, config: LLMConfig) -> None:
        """
        Initialize the LLM provider.

        Args:
            config: LLM configuration.
        """
        self._config = config
        self._model = None
        self._model_loaded = False

    def load_model(self) -> None:
        """
        Load the LLM model into memory.

        Raises:
            LLMError: If model loading fails.
        """
        if self._model_loaded:
            logger.warning("Model already loaded")
            return

        model_path = Path(self._config.model_path)
        if not model_path.exists():
            raise LLMError(f"Model file not found: {model_path}")

        logger.info(f"Loading LLM model from {model_path}")
        logger.info(f"Configuration: n_ctx={self._config.n_ctx}, n_gpu_layers={self._config.n_gpu_layers}")

        try:
            from llama_cpp import Llama

            self._model = Llama(
                model_path=str(model_path),
                n_ctx=self._config.n_ctx,
                n_gpu_layers=self._config.n_gpu_layers,
                seed=self._config.seed,
                verbose=False,
            )
            self._model_loaded = True
            logger.info("LLM model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load LLM model: {e}")
            raise LLMError(f"Failed to load LLM model: {str(e)}")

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
            LLMNotLoadedError: If model is not loaded.
            LLMGenerationError: If generation fails.
        """
        if not self._model_loaded:
            raise LLMNotLoadedError()

        max_tokens = max_tokens or self._config.max_tokens
        temperature = temperature if temperature is not None else self._config.temperature
        stop_sequences = stop_sequences or []

        logger.debug(f"Generating with max_tokens={max_tokens}, temperature={temperature}")

        try:
            response = self._model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=self._config.top_p,
                repeat_penalty=self._config.repeat_penalty,
                stop=stop_sequences if stop_sequences else None,
            )

            generated_text = response["choices"][0]["text"]
            logger.debug(f"Generated {len(generated_text)} characters")
            return generated_text.strip()

        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise LLMGenerationError(f"Generation failed: {str(e)}")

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
        # Use lower temperature for code generation
        code_temp = 0.05

        # Code-specific stop sequences
        stop_sequences = ["```\n", "\n\n\n", "# End of code"]

        return self.generate(
            prompt=prompt,
            temperature=code_temp,
            stop_sequences=stop_sequences,
        )

    def generate_with_chat_format(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        Generate using chat format for instruction-tuned models.

        Args:
            system_prompt: System instruction.
            user_message: User's message/question.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.

        Returns:
            Generated response.
        """
        # Qwen2.5-Coder chat format
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        return self.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop_sequences=["<|im_end|>", "<|im_start|>"],
        )

    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready."""
        return self._model_loaded

    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            "model_path": self._config.model_path,
            "loaded": self._model_loaded,
            "context_size": self._config.n_ctx,
            "gpu_layers": self._config.n_gpu_layers,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
        }

    def unload_model(self) -> None:
        """Unload the model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._model_loaded = False
            logger.info("LLM model unloaded")

    def __del__(self) -> None:
        """Cleanup when provider is destroyed."""
        self.unload_model()
