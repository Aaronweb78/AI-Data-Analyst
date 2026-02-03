"""
Configuration management for the AI Data Analyst application.
All configuration values are centralized here to avoid hardcoding.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class LLMConfig:
    """Configuration for the LLM provider."""
    model_path: str = "llm_models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
    n_ctx: int = 8192
    n_gpu_layers: int = -1  # -1 means full GPU offload
    temperature: float = 0.1
    max_tokens: int = 2048
    top_p: float = 0.95
    repeat_penalty: float = 1.1
    seed: int = 42


@dataclass
class SandboxConfig:
    """Configuration for the code execution sandbox."""
    max_execution_time: int = 30  # seconds
    max_memory_mb: int = 1024
    allowed_modules: list[str] = field(default_factory=lambda: [
        'pandas', 'numpy', 'datetime', 'math', 'statistics',
        'collections', 'itertools', 'functools', 're'
    ])
    blocked_patterns: list[str] = field(default_factory=lambda: [
        'import os', 'import sys', 'subprocess', 'eval(', 'exec(',
        '__import__', 'open(', 'file(', 'input(', 'compile(',
        'globals(', 'locals(', 'vars(', 'dir(', 'getattr(',
        'setattr(', 'delattr(', 'hasattr(', '__builtins__',
        'breakpoint(', 'help(', 'memoryview(', 'bytearray('
    ])


@dataclass
class DataConfig:
    """Configuration for data handling."""
    upload_dir: str = "uploads"
    cache_dir: str = "cache"
    max_file_size_mb: int = 100
    allowed_extensions: list[str] = field(default_factory=lambda: [
        '.csv', '.xlsx', '.xls', '.sqlite', '.db', '.json', '.parquet'
    ])
    sample_rows: int = 5
    max_unique_values_display: int = 20


@dataclass
class APIConfig:
    """Configuration for the Flask API."""
    host: str = "0.0.0.0"
    port: int = 5000
    debug: bool = True
    secret_key: str = field(default_factory=lambda: os.urandom(24).hex())
    max_content_length_mb: int = 100


@dataclass
class Config:
    """Main configuration container."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    data: DataConfig = field(default_factory=DataConfig)
    api: APIConfig = field(default_factory=APIConfig)
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent)

    def __post_init__(self) -> None:
        """Ensure directories exist after initialization."""
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        dirs = [
            self.base_dir / self.data.upload_dir,
            self.base_dir / self.data.cache_dir,
            self.base_dir / "llm_models",
        ]
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)

    @property
    def upload_path(self) -> Path:
        """Get the full upload directory path."""
        return self.base_dir / self.data.upload_dir

    @property
    def cache_path(self) -> Path:
        """Get the full cache directory path."""
        return self.base_dir / self.data.cache_dir

    @property
    def model_path(self) -> Path:
        """Get the full model path."""
        return self.base_dir / self.llm.model_path

    @classmethod
    def from_env(cls) -> "Config":
        """Create configuration from environment variables."""
        config = cls()

        # Override with environment variables if present
        if model_path := os.getenv("LLM_MODEL_PATH"):
            config.llm.model_path = model_path

        if n_ctx := os.getenv("LLM_CONTEXT_SIZE"):
            config.llm.n_ctx = int(n_ctx)

        if port := os.getenv("API_PORT"):
            config.api.port = int(port)

        if debug := os.getenv("API_DEBUG"):
            config.api.debug = debug.lower() in ("true", "1", "yes")

        return config


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
