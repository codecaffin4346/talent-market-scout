"""Graph wiring. Read this file top to bottom to see the whole agent.

intake -> assess_request --(clear?)--> plan --(approve?)--> fetch_agent <-> fetch_tools
            ^      | no                    \\-> review_plan (pause) -/        |
            |      v                                                       check_coverage
            +-- clarify (pause)                                   (enough?) /      \\ no, retries left
                                                                           v        broaden -> fetch_agent
                                                          prepare_analysis --Send--> analyse_batch x N
                                                                                     -> aggregate -> write_brief -> remember
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes as n
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)

    g.add_node("intake", n.intake)
    g.add_node("assess_request", n.assess_request)
    g.add_node("clarify", n.clarify)
    g.add_node("plan", n.plan)
    g.add_node("review_plan", n.review_plan, destinations=("plan", "fetch_agent"))
    g.add_node("fetch_agent", n.fetch_agent)
    g.add_node("fetch_tools", n.fetch_tools)
    g.add_node("check_coverage", n.check_coverage)
    g.add_node("broaden", n.broaden)
    g.add_node("prepare_analysis", n.prepare_analysis)
    g.add_node("analyse_batch", n.analyse_batch)
    g.add_node("aggregate", n.aggregate_node)
    g.add_node("write_brief", n.write_brief)
    g.add_node("remember", n.remember)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: is the request clear? (no -> pause and ask)
    g.add_conditional_edges("assess_request", n.route_clarity, ["clarify", "plan"])
    g.add_edge("clarify", "assess_request")          # re-assess with the answers
    g.add_conditional_edges("plan", n.route_plan, ["review_plan", "fetch_agent"])
    # Tool-calling loop: the model asks for searches until it is satisfied.
    g.add_conditional_edges("fetch_agent", n.route_after_agent, ["fetch_tools", "check_coverage"])
    g.add_edge("fetch_tools", "fetch_agent")
    # Decision 2: enough postings? (no -> broaden and fetch again, max 2 times)
    g.add_conditional_edges("check_coverage", n.route_enough, ["broaden", "prepare_analysis"])
    g.add_edge("broaden", "fetch_agent")
    # Map-reduce: one parallel analyse_batch per batch via Send, joined at aggregate.
    g.add_conditional_edges("prepare_analysis", n.fan_out, ["analyse_batch", "aggregate"])
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "remember")
    g.add_edge("remember", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
