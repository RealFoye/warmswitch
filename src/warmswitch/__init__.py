"""warmswitch: a multi-model routing gateway that warms the next model's
prefix cache while your agent runs tools."""

from .prefix import ModelFormat, lcp, stable_prefix
from .templates import get_template

__version__ = "0.1.0"

__all__ = ["ModelFormat", "lcp", "stable_prefix", "get_template", "__version__"]
