"""Graph nodes and routing functions.

Each node reads a few state fields and returns only the fields it owns.
Routing functions are pure: they look at state and name the next node.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Command, Send, interrupt

from . import prompts
from .analytics import aggregate, dedupe, evidence_for, title_matches
from .config import settings
from .llm import get_llm
from .render import render_markdown
from .schemas import (
    ADZUNA_COUNTRIES, BatchExtraction, BriefDraft, ClarityAssessment, HiringOutlook, Insight, InsightDraft,
    MarketBrief, Recommendations, RunNotes, SalaryBand, SearchPlan,
)
from .state import BatchState, ScoutState
from .tools import TOOLS_BY_NAME, JobsAPIError

log = logging.getLogger(__name__)
PREFS_NS = "preferences"


# =================================================================== 1. intake
def intake(state: ScoutState, *, store: BaseStore) -> dict:
    """Normalise the input and pull remembered preferences (long-term memory)."""
    user_id = state.get("user_id") or "default"
    prefs = store.get((PREFS_NS, user_id), "prefs")
    prefs = prefs.value if prefs else {}
    request = state.get("request") or ", ".join(
        x for x in [state.get("role"), state.get("location")] if x)
    out = {"request": request.strip(), "user_id": user_id, "clarify_rounds": 0,
           "attempt": 0, "tool_rounds": 0, "fetch_messages": []}
    if not state.get("currency") and prefs.get("currency"):
        out["currency"] = prefs["currency"]
        out["assumptions"] = [f"Currency {prefs['currency']} taken from your saved preference."]
    return out


# ========================================================== 2. assess + clarify
def assess_request(state: ScoutState) -> dict:
    """LLM judges whether the request is searchable; code enforces hard rules."""
    qa = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in state.get("qa_log", [])) or "(none)"
    fields = {k: state.get(k) for k in ("role", "location", "seniority", "work_mode", "currency") if state.get(k)}
    rounds = state.get("clarify_rounds", 0)
    a: ClarityAssessment = get_llm().structured(ClarityAssessment, [
        SystemMessage(prompts.ASSESS_SYSTEM),
        HumanMessage(prompts.ASSESS_USER.format(request=state["request"], fields=fields or "(none)",
                                                qa=qa, rounds=rounds, max_rounds=settings.max_clarify_rounds)),
    ])
    assumptions = list(a.assumptions)
    is_clear = a.is_clear and bool(a.role) and a.country is not None
    questions = a.questions[:3]
    if not is_clear and not questions:  # model said unclear but gave nothing to ask
        questions = ["Which exact job title and which city or region should I search?"]
    if not is_clear and rounds >= settings.max_clarify_rounds:
        # Budget used: proceed on best interpretation and say so in the brief.
        is_clear = True
        assumptions.append("Clarification limit reached; proceeding with best interpretation "
                           f"'{a.role}' in '{a.location_text or a.country}'.")
    country = a.country
    if country is None:
        country = "us"
        assumptions.append("Could not map the location to a supported country; defaulted to US.")
    return {
        "is_clear": is_clear, "clarify_questions": [] if is_clear else questions,
        "role": a.role, "location": a.location_text, "country": country,
        "seniority": a.seniority or state.get("seniority"),
        "work_mode": a.work_mode or state.get("work_mode"),
        "currency": state.get("currency") or a.currency,
        "assumptions": assumptions if is_clear else [],
    }


def route_clarity(state: ScoutState) -> Literal["clarify", "plan"]:
    return "plan" if state.get("is_clear") else "clarify"


def _pair_answers(questions: list[str], resume) -> list[str]:
    if isinstance(resume, dict):
        resume = resume.get("answers", resume)
    if isinstance(resume, dict):
        return [str(resume.get(q, "")) for q in questions]
    if isinstance(resume, (list, tuple)):
        ans = [str(x) for x in resume]
        return (ans + [""] * len(questions))[: len(questions)]
    return [str(resume)] + [""] * (len(questions) - 1) if len(questions) > 1 else [str(resume)]


def clarify(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP: pause the run and wait for answers.

    interrupt() saves the checkpoint and returns control to the caller. When the caller
    sends Command(resume=answers) on the same thread_id, this node re-runs from the top
    and interrupt() returns the answers instead of pausing.
    """
    questions = state["clarify_questions"]
    resume = interrupt({"type": "clarify", "questions": questions, "request": state["request"]})
    answers = _pair_answers(questions, resume)
    if len(questions) > 1 and isinstance(resume, str):
        qa = [{"question": " / ".join(questions), "answer": resume}]
    else:
        qa = [{"question": q, "answer": a or "(no answer)"} for q, a in zip(questions, answers)]
    return {"qa_log": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1, "clarify_questions": []}


# ===================================================================== 3. plan
def plan(state: ScoutState) -> dict:
    fb = state.get("plan_feedback")
    feedback = (f"The user reviewed the previous plan {json.dumps(state.get('plan'))} "
                f"and asked: {fb}" if fb else "")
    p: SearchPlan = get_llm().structured(SearchPlan, [
        SystemMessage(prompts.PLAN_SYSTEM),
        HumanMessage(prompts.PLAN_USER.format(
            role=state["role"], seniority=state.get("seniority") or "any",
            location=state.get("location") or "(whole country)", country=state["country"],
            work_mode=state.get("work_mode") or "any", feedback=feedback)),
    ])
    p.country = state["country"]  # the clarify step owns the country decision
    return {"plan": p.model_dump(), "plan_feedback": None}


def route_plan(state: ScoutState) -> Literal["review_plan", "fetch_agent"]:
    return "review_plan" if state.get("approve_plan") else "fetch_agent"


def review_plan(state: ScoutState) -> Command[Literal["plan", "fetch_agent"]]:
    """Optional second pause: approve, edit fields, or describe a change in words."""
    resp = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if resp in (True, None) or (isinstance(resp, str) and resp.strip().lower() in ("", "y", "yes", "ok", "approve")):
        return Command(goto="fetch_agent")
    if isinstance(resp, dict):
        merged = SearchPlan.model_validate({**state["plan"], **resp}).model_dump()
        return Command(goto="fetch_agent", update={"plan": merged})
    return Command(goto="plan", update={"plan_feedback": str(resp)})


# ======================================================= 4. fetch (tool calling)
def fetch_agent(state: ScoutState) -> dict:
    """The model decides which search_jobs calls to make for the current plan."""
    msgs = list(state.get("fetch_messages") or [])
    if not msgs:
        msgs = [SystemMessage(prompts.FETCH_SYSTEM),
                HumanMessage(prompts.FETCH_USER.format(attempt=state.get("attempt", 0) + 1,
                                                       plan=json.dumps(state["plan"], indent=1)))]
    rounds = state.get("tool_rounds", 0)
    if rounds >= settings.max_tool_rounds:
        ai = AIMessage("Tool-round budget reached; stopping this attempt.")
    else:
        try:
            ai = get_llm().tool_model().invoke(msgs)
        except Exception as e:  # LLM outage: fall back to a deterministic call per title
            log.warning("tool model failed, using deterministic calls: %s", e)
            ai = _deterministic_calls(state["plan"]) if rounds == 0 else AIMessage("stop")
    return {"fetch_messages": msgs + [ai], "tool_rounds": rounds + 1}


def _deterministic_calls(p: dict) -> AIMessage:
    per = max(20, p["target_postings"] // max(1, len(p["title_variants"])))
    calls = [{"name": "search_jobs", "id": f"det-{i}", "args": {
        "title": t, "country": p["country"], "where": p["where"],
        "max_days_old": p["max_days_old"], "max_results": per}}
        for i, t in enumerate(p["title_variants"])]
    return AIMessage("", tool_calls=calls)


def route_after_agent(state: ScoutState) -> Literal["fetch_tools", "check_coverage"]:
    last = state["fetch_messages"][-1]
    return "fetch_tools" if getattr(last, "tool_calls", None) else "check_coverage"


def fetch_tools(state: ScoutState) -> dict:
    """Execute the model's tool calls. Full postings go to state; the model only sees a summary."""
    msgs = list(state["fetch_messages"])
    new: dict[str, dict] = {}
    errors: list[str] = []
    have = len(state.get("postings") or {})
    for call in msgs[-1].tool_calls:
        tool = TOOLS_BY_NAME.get(call["name"])
        if tool is None:
            msgs.append(ToolMessage(f"Unknown tool {call['name']}", tool_call_id=call["id"]))
            continue
        if have + len(new) >= settings.max_postings:
            msgs.append(ToolMessage("Posting cap reached; no more searches needed.", tool_call_id=call["id"]))
            continue
        try:
            res = tool.invoke(call["args"])
        except JobsAPIError as e:
            errors.append(f"fatal: {e}")
            msgs.append(ToolMessage(f"ERROR (not retryable): {e}", tool_call_id=call["id"]))
            continue
        except Exception as e:
            errors.append(f"search {call['args']} failed: {e}")
            msgs.append(ToolMessage(f"ERROR: {e}", tool_call_id=call["id"]))
            continue
        got = res.get("postings", [])
        for p in got:
            new[p["id"]] = p
        if res.get("error"):
            errors.append(res["error"])
        sample = "; ".join(p["title"] for p in got[:5])
        msgs.append(ToolMessage(
            f"{len(got)} postings returned ({res.get('total_available', 0)} available). "
            f"Sample titles: {sample or '-'}" + (f" Partial: {res['error']}" if res.get("error") else ""),
            tool_call_id=call["id"]))
    return {"fetch_messages": msgs, "postings": new, "api_errors": errors}


def _search_titles(state: ScoutState) -> list[str]:
    p = state["plan"]
    return list(p["title_variants"]) + list(p.get("broader_titles") or [])


def check_coverage(state: ScoutState) -> dict:
    unique, removed = dedupe((state.get("postings") or {}).values())
    relevant = sum(title_matches(p["title"], _search_titles(state)) for p in unique)
    p = state["plan"]
    return {"attempt_log": [{
        "attempt": state.get("attempt", 0), "titles": p["title_variants"], "where": p["where"] or "(country)",
        "max_days_old": p["max_days_old"], "unique_postings": len(unique),
        "duplicates_removed": removed, "title_relevant": relevant}]}


def route_enough(state: ScoutState) -> Literal["broaden", "prepare_analysis"]:
    last = state["attempt_log"][-1]
    fatal = any(e.startswith("fatal:") for e in state.get("api_errors", []))
    if fatal or last["title_relevant"] >= settings.min_postings:
        return "prepare_analysis"
    if state.get("attempt", 0) >= settings.max_retries:
        return "prepare_analysis"
    return "broaden"


def broaden(state: ScoutState) -> dict:
    """Deterministic widening, cheapest change first:
    retry 1 -> add broader titles and double the date window;
    retry 2 -> drop the city filter (whole country) and widen dates again."""
    p = dict(state["plan"])
    attempt = state.get("attempt", 0) + 1
    note = ""
    if attempt == 1:
        titles = list(dict.fromkeys(p["title_variants"] + (p.get("broader_titles") or [])))[:6]
        p.update(title_variants=titles, max_days_old=min(p["max_days_old"] * 2, 90))
        note = f"Broadened search: added titles {titles} and widened dates to {p['max_days_old']} days."
    else:
        if p["where"]:
            note = f"Broadened search: dropped location filter '{p['where']}' to search the whole country."
            p["where"] = ""
        p["max_days_old"] = min(p["max_days_old"] * 2, 180)
        note += f" Date window {p['max_days_old']} days."
    return {"plan": p, "attempt": attempt, "fetch_messages": [], "tool_rounds": 0,
            "assumptions": [note.strip()]}


# ================================================== 5. analyse (map-reduce)
def prepare_analysis(state: ScoutState) -> dict:
    unique, _ = dedupe((state.get("postings") or {}).values())
    warnings = []
    last = state["attempt_log"][-1]
    if last["title_relevant"] < settings.min_postings:
        warnings.append(f"Only {last['title_relevant']} title-relevant postings found after "
                        f"{state.get('attempt', 0)} broadened search(es) (target {settings.min_postings}); "
                        "findings are directional.")
    for e in state.get("api_errors", []):
        warnings.append(f"Jobs API: {e}")
    if len(unique) > settings.max_postings:
        warnings.append(f"Capped analysis at the {settings.max_postings} most recent postings of {len(unique)}.")
    return {"warnings": warnings}


def _analysis_set(state: ScoutState) -> list[dict]:
    unique, _ = dedupe((state.get("postings") or {}).values())
    unique.sort(key=lambda p: p.get("created") or "", reverse=True)
    return unique[: settings.max_postings]


def fan_out(state: ScoutState):
    """Split postings into batches and analyse them in parallel with Send."""
    posts = _analysis_set(state)
    if not posts:
        return "aggregate"
    n = settings.batch_size
    compact = [{"id": p["id"], "title": p["title"], "company": p["company"],
                "location": p["location"], "description": p["description"][:700]} for p in posts]
    return [Send("analyse_batch", {"batch_id": i // n, "role": state["role"], "postings": compact[i:i + n]})
            for i in range(0, len(compact), n)]


def analyse_batch(batch: BatchState) -> dict:
    """One LLM call per batch. On failure, degrade (no skills) instead of crashing."""
    ids = [p["id"] for p in batch["postings"]]
    error = None
    try:
        out: BatchExtraction = get_llm().structured(BatchExtraction, [
            SystemMessage(prompts.EXTRACT_SYSTEM.format(role=batch["role"])),
            HumanMessage(json.dumps(batch["postings"], ensure_ascii=False)),
        ])
        got = {e.posting_id: e.model_dump() for e in out.postings if e.posting_id in ids}
    except Exception as e:
        got, error = {}, f"batch {batch['batch_id']} extraction failed: {e}"
    missing = [i for i in ids if i not in got]
    for i in missing:  # unseen postings count for volume but contribute no skills
        got[i] = {"posting_id": i, "relevant": True, "skills": [], "seniority": "unknown"}
    return {"batch_results": [{"batch_id": batch["batch_id"], "extractions": got,
                               "n_missing": len(missing), "error": error}]}


def aggregate_node(state: ScoutState) -> dict:
    posts = _analysis_set(state)
    extractions: dict[str, dict] = {}
    warnings = []
    for b in state.get("batch_results", []):
        extractions.update(b["extractions"])
        if b.get("error"):
            warnings.append(b["error"])
        elif b.get("n_missing"):
            warnings.append(f"batch {b['batch_id']}: model skipped {b['n_missing']} postings (counted, no skills).")
    ccy = (state.get("currency") or ADZUNA_COUNTRIES.get(state["country"], "USD")).upper()
    if ccy not in settings.fx_to_usd:
        warnings.append(f"Unknown currency {ccy}; using local currency instead.")
        ccy = ADZUNA_COUNTRIES.get(state["country"], "USD")
    stats = aggregate(posts, extractions, ccy)
    stats["batches"] = len(state.get("batch_results", []))
    return {"stats": stats, "warnings": warnings}


# ================================================================ 6. brief
def write_brief(state: ScoutState) -> dict:
    stats = state["stats"]
    role, loc = state["role"], state.get("location") or state["country"].upper()
    if state.get("location") and not state["plan"]["where"]:
        loc += f" (data widened to all of {state['country'].upper()})"
    notes = state.get("assumptions", []) + state.get("warnings", [])
    if stats["n_relevant"] == 0:
        draft = BriefDraft.model_construct(
            summary=f"No relevant postings for {role} in {loc} were found in the search window, "
                    "so no market figures can be given. Try a different title or a wider location.",
            insights=[InsightDraft(statement="No relevant postings were found after broadening the search.",
                                   stat_ref="volume")],
            suggested_title=role, lead_skills=[], hiring_outlook="Hard to fill",
            outlook_reason="Zero matching postings: the role is very niche here or the title is uncommon.")
    else:
        prompt_stats = {k: v for k, v in stats.items()}
        prompt_stats["salary"] = {k: v for k, v in stats["salary"].items() if k != "posting_ids"}
        draft = get_llm().structured(BriefDraft, [
            SystemMessage(prompts.BRIEF_SYSTEM),
            HumanMessage(prompts.BRIEF_USER.format(role=role, location=loc, notes=notes or "none",
                                                   stats=json.dumps(prompt_stats, indent=1))),
        ])

    insights = []
    for ins in draft.insights:
        n, conf, basis = evidence_for(ins.stat_ref, stats)
        insights.append(Insight(statement=ins.statement, confidence=conf, n_postings=n, basis=basis))

    top_skills = [s["skill"] for s in stats["skills"]["top"]]
    lead = [s for s in draft.lead_skills if s in top_skills] or top_skills[:5]
    sal = stats["salary"]
    band = SalaryBand(currency=sal["currency"], low=sal.get("p25"), median=sal.get("median"),
                      high=sal.get("p75"), n_postings=sal["n"],
                      note=("Middle 50% of disclosed annualised pay." if sal["n"] >= 4
                            else "Too few postings disclose pay to suggest a band."))
    if sal["n"] < 4:
        band.low = band.median = band.high = None

    qa = state.get("qa_log", [])
    brief = MarketBrief(
        role=role, location=loc, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=draft.summary, insights=insights,
        recommendations=Recommendations(job_title=draft.suggested_title, salary_band=band, lead_skills=lead),
        hiring_outlook=HiringOutlook(rating=draft.hiring_outlook, reason=draft.outlook_reason),
        run_notes=RunNotes(
            request=state["request"], questions_asked=[x["question"] for x in qa],
            answers_given=[x["answer"] for x in qa], search_plan=state["plan"],
            search_attempts=len(state.get("attempt_log", [])),
            postings_fetched=len(state.get("postings") or {}), postings_analysed=stats["n_analysed"],
            postings_relevant=stats["n_relevant"], batches=stats.get("batches", 0),
            assumptions=list(dict.fromkeys(state.get("assumptions", []))),
            warnings=list(dict.fromkeys(state.get("warnings", []))),
        ),
        stats=stats,
    )
    data = brief.model_dump()
    return {"brief": data, "brief_markdown": render_markdown(data, state.get("attempt_log", []))}


def remember(state: ScoutState, *, store: BaseStore) -> dict:
    """Long-term memory: save preferences that should carry over to the next run."""
    user_id = state.get("user_id") or "default"
    old = store.get((PREFS_NS, user_id), "prefs")
    prefs = dict(old.value) if old else {}
    if state.get("currency"):
        prefs["currency"] = state["currency"].upper()
    prefs["last_country"] = state.get("country")
    store.put((PREFS_NS, user_id), "prefs", prefs)
    return {}
