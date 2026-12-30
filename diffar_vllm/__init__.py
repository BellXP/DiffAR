"""Zero-patch vLLM 0.21.0 serving package for DiffAR v1.2."""

from .config import DiffARServeConfig
from .plugin import register

__all__ = [
    "DiffARServeConfig",
    "register",
]
