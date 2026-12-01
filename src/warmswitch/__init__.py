"""warmswitch: a multi-model routing gateway that warms the next model's
prefix cache while your agent runs tools."""

from .backends import Backend, SimBackend, WarmTarget
from .costmodel import Decider, DeciderConfig, LatencyModel
from .gateway import ChatOutcome, WarmSwitch
from .mapping import RetentionGate, TableMapper
from .predictor import TransitionPredictor
from .prefix import ModelFormat, lcp, stable_prefix
from .router import FixedRouter, RuleRouter
from .scheduler import SchedulerConfig, WarmScheduler
from .templates import get_template
from .types import Decision, GenerationResult

__version__ = "0.1.0"

__all__ = [
    "Backend", "SimBackend", "WarmTarget", "Decider", "DeciderConfig", "LatencyModel", "ChatOutcome",
    "WarmSwitch", "RetentionGate", "TableMapper", "TransitionPredictor", "ModelFormat", "lcp",
    "stable_prefix", "FixedRouter", "RuleRouter", "SchedulerConfig", "WarmScheduler", "get_template",
    "Decision", "GenerationResult", "__version__",
]
