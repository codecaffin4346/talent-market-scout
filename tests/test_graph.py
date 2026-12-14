"""End-to-end graph tests with no network: fake LLM + fake jobs backend."""
import pytest
from langgraph.store.memory import InMemoryStore

from scout import build_graph
from scout.llm import set_llm
from scout.runner import new_config, step
from scout.tools import JobsAPIError, set_jobs_backend
from tests.fakes import FakeLLM, make_backend


@pytest.fixture
def llm():
    f = FakeLLM()
    set_llm(f)
    yield f
    set_llm(None)


def run(app, request, answers=(), **extra):
    cfg = new_config()
    r = step(app, cfg, start={"request": request, **extra})
    payloads = []
    answers = list(answers)
    while r["status"] == "interrupt":
        payloads.append(r["payload"])
        r = step(app, cfg, resume=answers.pop(0) if answers else "not sure")
    return r["state"], payloads, cfg


def test_clear_request_goes_straight_through(llm):
    set_jobs_backend(make_backend(80))
    state, pauses, _ = run(build_graph(), "Data Analyst, Bangalore")
    assert pauses == []
    b = state["brief"]
    assert b["run_notes"]["questions_asked"] == []
    assert state["country"] == "in"
    assert b["recommendations"]["salary_band"]["currency"] == "INR"
    assert all(i["confidence"] in ("High", "Medium", "Low") for i in b["insights"])
    assert "Made-up Skill" not in b["recommendations"]["lead_skills"]   # hallucinated skill filtered
    assert "# Talent Market Brief" in state["brief_markdown"]


def test_skills_merged_and_counted_once(llm):
    set_jobs_backend(make_backend(80))
    state, _, _ = run(build_graph(), "Data Analyst, London")
    skills = {s["skill"]: s["postings"] for s in state["stats"]["skills"]["top"]}
    assert "PostgreSQL" in skills and "Postgres" not in skills
    # "Postgres" and "PostgreSQL" in one ad must count once
    assert skills["PostgreSQL"] <= state["stats"]["skills"]["n"]


def test_ambiguous_request_pauses_and_resumes(llm):
    set_jobs_backend(make_backend(80))
    state, pauses, cfg = run(build_graph(), "Engineer, Texas", answers=[["Software", "Austin"]])
    assert len(pauses) == 1 and pauses[0]["type"] == "clarify"
    assert 1 <= len(pauses[0]["questions"]) <= 3
    assert state["role"] == "Software Engineer"
    assert state["brief"]["run_notes"]["answers_given"] == ["Software", "Austin"]


def test_vague_answers_hit_the_cap_and_proceed(llm):
    set_jobs_backend(make_backend(80))
    state, pauses, _ = run(build_graph(), "Engineer, Texas", answers=["not sure", "whatever"])
    assert len(pauses) == 2                       # max_clarify_rounds
    assert any("Clarification limit" in a for a in state["brief"]["run_notes"]["assumptions"])
    assert state["brief"]


def test_thin_market_broadens_twice_then_continues(llm):
    backend = make_backend(where_counts={"default": 3})
    set_jobs_backend(backend)
    state, _, _ = run(build_graph(), "Underwater Welder, Shetland")
    assert len(state["attempt_log"]) == 3        # first try + 2 retries
    assert backend.calls[-1]["where"] == ""     # second retry dropped the city
    assert any("directional" in w for w in state["brief"]["run_notes"]["warnings"])


def test_more_than_200_postings_are_batched_in_parallel(llm):
    llm.plan_target = 320
    set_jobs_backend(make_backend(160))         # 2 title variants x 160 -> ~320 postings
    state, _, _ = run(build_graph(), "Data Analyst, London")
    assert state["stats"]["n_analysed"] > 200
    assert state["stats"]["batches"] >= 5
    assert llm.calls.count("BatchExtraction") == state["stats"]["batches"]


def test_malformed_batch_output_degrades_not_crashes(llm):
    llm.fail_batches = 1
    set_jobs_backend(make_backend(80))
    state, _, _ = run(build_graph(), "Data Analyst, London")
    assert any("extraction failed" in w for w in state["brief"]["run_notes"]["warnings"])
    assert state["stats"]["n_analysed"] > 0


def test_fatal_api_error_yields_empty_brief(llm):
    set_jobs_backend(make_backend(fail=JobsAPIError("Adzuna HTTP 401: bad key")))
    state, _, _ = run(build_graph(), "Data Analyst, London")
    assert state["stats"]["n_relevant"] == 0
    assert len(state["attempt_log"]) == 1        # no pointless retries on auth errors
    assert state["brief"]["recommendations"]["salary_band"]["median"] is None


def test_transient_errors_are_reported(llm):
    set_jobs_backend(make_backend(60, partial_error=True))
    state, _, _ = run(build_graph(), "Data Analyst, London")
    assert any("timeout" in w for w in state["brief"]["run_notes"]["warnings"])


def test_plan_approval_pause_accepts_edits(llm):
    backend = make_backend(80)
    set_jobs_backend(backend)
    state, pauses, _ = run(build_graph(), "Data Analyst, London", approve_plan=True,
                           answers=[{"max_days_old": 14}])
    assert pauses[0]["type"] == "approve_plan"
    assert all(c["max_days_old"] == 14 for c in backend.calls)


def test_currency_preference_remembered_across_runs(llm):
    set_jobs_backend(make_backend(60))
    store = InMemoryStore()
    app = build_graph(store=store)
    s1, _, _ = run(app, "Data Analyst, London", currency="USD", user_id="csm-1")
    assert s1["brief"]["recommendations"]["salary_band"]["currency"] == "USD"
    s2, _, _ = run(app, "Data Analyst, Manchester", user_id="csm-1")   # new thread, no currency given
    assert s2["brief"]["recommendations"]["salary_band"]["currency"] == "USD"
    assert any("saved preference" in a for a in s2["brief"]["run_notes"]["assumptions"])
