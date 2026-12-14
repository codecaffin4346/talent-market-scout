"""Typed graph state.

Every field is written by a specific node; see the table in README.md.
Fields with a reducer (Annotated[..., op]) are *appended to* by parallel branches
or repeated loops; everything else is overwritten by the node that owns it.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AnyMessage


def merge_postings(existing: dict[str, dict], new: dict[str, dict]) -> dict[str, dict]:
    """Reducer: postings keyed by id, so re-fetching the same ad never double counts."""
    out = dict(existing or {})
    out.update(new or {})
    return out


class ScoutState(TypedDict, total=False):
    # ---- intake (input) ----
    request: str                        # free-text hiring request, e.g. "Engineer, Texas"
    role: str                           # structured fields, optional on input,
    location: str                       # refined by assess_request
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]             # brief currency; falls back to stored preference, then local
    user_id: str                        # namespace for long-term memory (Store)

    # ---- clarification (human-in-the-loop) ----
    country: Optional[str]              # Adzuna country code
    is_clear: bool
    clarify_questions: list[str]        # questions pending in the current pause
    clarify_rounds: int                 # how many pauses so far (capped)
    qa_log: Annotated[list[dict], operator.add]   # [{"question":..,"answer":..}] across rounds
    assumptions: Annotated[list[str], operator.add]

    # ---- plan ----
    plan: dict                          # SearchPlan.model_dump()
    approve_plan: bool                  # input flag: pause for plan approval before fetching
    plan_feedback: Optional[str]        # user's edit at the optional plan-approval pause

    # ---- fetch (tool-calling loop) ----
    fetch_messages: list[AnyMessage]    # scratchpad for the current attempt (reset each attempt)
    tool_rounds: int                    # model<->tool round trips in this attempt
    postings: Annotated[dict[str, dict], merge_postings]   # deduped by id across all attempts
    attempt: int                        # 0 = first search, 1..2 = broadened retries
    attempt_log: Annotated[list[dict], operator.add]
    api_errors: Annotated[list[str], operator.add]

    # ---- analysis (map-reduce via Send) ----
    batch_results: Annotated[list[dict], operator.add]   # one entry per batch, appended in parallel
    stats: dict                         # deterministic aggregates computed in code

    # ---- output ----
    brief: dict                         # MarketBrief.model_dump()
    brief_markdown: str
    warnings: Annotated[list[str], operator.add]


class BatchState(TypedDict):
    """Private input for one parallel analyse_batch branch (sent with Send)."""
    batch_id: int
    role: str
    postings: list[dict[str, Any]]
