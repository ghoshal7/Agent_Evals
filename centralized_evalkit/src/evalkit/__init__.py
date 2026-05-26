"""
evalkit — a centralized evaluation library for GenAI applications.

Public API:
    from evalkit import Dataset, Example, run_experiment, RegressionGate
    from evalkit.catalog import Faithfulness, Completeness, Relevance, ...
"""
from .types import (
    UseCase, Dimension,
    Message, ToolCall, RetrievedDoc, TraceView,
    Example, EvalInput, Score, Evaluator,
)
from .runner import Dataset, ExperimentResults, run_experiment, TraceProvider
from .gates import RegressionGate, GateConfig, GateReport
from .judge import Judge

__all__ = [
    # types / contracts
    "UseCase", "Dimension",
    "Message", "ToolCall", "RetrievedDoc", "TraceView",
    "Example", "EvalInput", "Score", "Evaluator",
    # runner
    "Dataset", "ExperimentResults", "run_experiment", "TraceProvider",
    # change management
    "RegressionGate", "GateConfig", "GateReport",
    # judge
    "Judge",
]
