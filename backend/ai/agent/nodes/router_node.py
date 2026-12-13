"""LangGraph router node and conditional fan-out edge dispatcher."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backend.ai.agent.contracts import IntentType
from backend.ai.agent.state import AgentState

if TYPE_CHECKING:
    from backend.ai.agent.router import IntentRouter


def router_node(state: AgentState, router: IntentRouter | None = None) -> dict[str, Any]:
    """LangGraph node executing autonomous intent planning and parameter synthesis."""
    query = state.get("query", "").strip()
    history = state.get("conversation_history") or []
    if router is None:
        from backend.ai.agent.router import IntentRouter

        active_router = IntentRouter()
    else:
        active_router = router

    decision = active_router.route(query, conversation_history=history)
    has_doc = bool(state.get("doc_id") or state.get("doc_ids"))

    resolved_intent = decision.intent
    if has_doc:
        if resolved_intent == IntentType.OUT_OF_SCOPE:
            resolved_intent = IntentType.TEXTUAL_RESEARCH
        elif resolved_intent == IntentType.FINANCIAL_METRIC and decision.tickers:
            resolved_intent = IntentType.MIXED_RESEARCH

    step_understanding = {
        "step": "Understanding question",
        "status": "completed",
        "description": f"Classified intent as {resolved_intent.value} ({decision.execution_strategy.value})",
        "duration_ms": None,
    }

    metrics_desc = (
        f"Resolved tickers: {decision.tickers or ['none']}, "
        f"metrics: {decision.query_plan.metrics if decision.query_plan else []}"
    )
    step_metrics = {
        "step": "Resolving metrics",
        "status": "completed" if resolved_intent != IntentType.OUT_OF_SCOPE else "skipped",
        "description": metrics_desc if resolved_intent != IntentType.OUT_OF_SCOPE else "Skipped for out-of-scope query",
        "duration_ms": None,
    }

    state_update: dict[str, Any] = {
        "intent": resolved_intent.value,
        "routing_decision": decision.model_dump(),
        "query_plan": decision.query_plan.model_dump() if decision.query_plan else None,
        "sql_params": decision.sql_params.model_dump() if decision.sql_params else None,
        "rag_params": decision.rag_params.model_dump() if decision.rag_params else None,
        "web_params": decision.web_params.model_dump() if decision.web_params else None,
        "execution_strategy": decision.execution_strategy.value,
        "activity_timeline": [step_understanding, step_metrics],
    }
    if decision.token_usage:
        state_update["llm_usage"] = [decision.token_usage]
    return state_update


def route_next_step(state: AgentState) -> list[str] | str:
    """LangGraph conditional edge function determining fan-out or direct routing."""
    intent = state.get("intent")
    has_doc = bool(state.get("doc_id") or state.get("doc_ids"))

    if intent == IntentType.OUT_OF_SCOPE.value and not has_doc:
        return "abstention_node"

    routing_decision = state.get("routing_decision") or {}
    target_tools = routing_decision.get("target_tools") or []

    query_plan = state.get("query_plan") or {}
    requires_sql = query_plan.get("requires_sql", False) or ("financial_sql_tool" in target_tools)
    requires_rag = query_plan.get("requires_rag", False) or ("hybrid_retriever" in target_tools)
    requires_web = query_plan.get("requires_web", False) or ("web_search_tool" in target_tools)

    if has_doc:
        tickers = list(routing_decision.get("tickers") or query_plan.get("tickers") or [])
        doc_nodes: list[str] = ["doc_node"]
        if tickers and requires_sql:
            doc_nodes.append("sql_node")
        if tickers and requires_rag:
            doc_nodes.append("rag_node")
        if requires_web:
            doc_nodes.append("web_node")
        return doc_nodes if len(doc_nodes) > 1 else doc_nodes[0]

    selected_nodes: list[str] = []
    if requires_sql:
        selected_nodes.append("sql_node")
    if requires_rag:
        selected_nodes.append("rag_node")
    if requires_web:
        selected_nodes.append("web_node")

    if len(selected_nodes) > 1:
        return selected_nodes
    if len(selected_nodes) == 1:
        return selected_nodes[0]

    if intent == IntentType.FINANCIAL_METRIC.value:
        return "sql_node"

    if intent == IntentType.TEXTUAL_RESEARCH.value:
        return "rag_node"

    if intent in (IntentType.MIXED_RESEARCH.value, IntentType.DEEP_RESEARCH_REPORT.value):
        return ["sql_node", "rag_node"]

    return "abstention_node"
