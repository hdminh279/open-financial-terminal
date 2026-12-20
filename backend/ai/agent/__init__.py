"""Corporate Filing Intelligence AI Agent Package.

Exports the primary ResearchAgent facade, domain contracts, state schema,
and graph compilation functions via lazy PEP 562 attribute loading so
lightweight contract/tool imports do not trigger LangGraph/Qdrant/ONNX on boot.
"""

from importlib import import_module
from typing import Any

from backend.ai.agent.contracts import (
    AbstentionInfo,
    AbstentionReason,
    AgentRequest,
    AgentResponse,
    ChartData,
    ChartType,
    Citation,
    ComparisonType,
    EvidenceItem,
    EvidenceSourceType,
    ExecutionStrategy,
    FinancialQueryPlan,
    IntentType,
    ReportSection,
    RoutingDecision,
    ToolExecutionResult,
    ToolExecutionStatus,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "build_agent_graph": ("backend.ai.agent.graph", "build_agent_graph"),
    "ResearchAgent": ("backend.ai.agent.research_agent", "ResearchAgent"),
    "AgentState": ("backend.ai.agent.state", "AgentState"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "ResearchAgent",
    "AgentState",
    "AgentRequest",
    "AgentResponse",
    "IntentType",
    "ComparisonType",
    "FinancialQueryPlan",
    "ChartType",
    "ChartData",
    "ReportSection",
    "Citation",
    "EvidenceItem",
    "EvidenceSourceType",
    "AbstentionInfo",
    "AbstentionReason",
    "ToolExecutionResult",
    "ToolExecutionStatus",
    "ExecutionStrategy",
    "RoutingDecision",
    "build_agent_graph",
]
