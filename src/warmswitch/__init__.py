"""warmswitch: a multi-model routing gateway that warms the next model's
prefix cache while your agent runs tools."""

from .backends import Backend, SimBackend, WarmTarget
from .costmodel import Decider, DeciderConfig, LatencyModel
from .predictor import TransitionPredictor
from .prefix import ModelFormat, lcp, stable_prefix
from .scheduler import SchedulerConfig, WarmScheduler
from .templates import get_template

__version__ = "0.1.0"

__all__ = [
    "Backend", "SimBackend", "WarmTarget", "Decider", "DeciderConfig", "LatencyModel", "TransitionPredictor",
    "ModelFormat", "lcp", "stable_prefix", "SchedulerConfig", "WarmScheduler", "get_template", "__version__",
]
