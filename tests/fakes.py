"""Offline fakes: a scripted LLM gateway and a synthetic jobs backend.

They let the full graph (pauses, tool loop, retries, Send fan-out) run in CI with no keys.
"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scout.schemas import (
    BatchExtraction, BriefDraft, ClarityAssessment, PostingExtraction, SearchPlan,
)

TEAMS = ["Finance", "Ops", "Marketing", "Risk", "HR"]
VAGUE = {"not sure", "any", "whatever", "dunno", "(no answer)", ""}


class FakeToolModel:
    def __init__(self, parent):
        self.parent = parent

    def invoke(self, msgs):
        self.parent.tool_invocations += 1
        if isinstance(msgs[-1], ToolMessage):
            return AIMessage("Collected postings for all title variants.")
        plan = json.loads(msgs[-1].content.split("\n", 1)[1])
        per = max(1, plan["target_postings"] // len(plan["title_variants"]))
        return AIMessage("", tool_calls=[
            {"name": "search_jobs", "id": f"c{i}", "args": {
                "title": t, "country": plan["country"], "where": plan["where"],
                "max_days_old": plan["max_days_old"], "max_results": per}}
            for i, t in enumerate(plan["title_variants"])])


class FakeLLM:
    def __init__(self, fail_batches: int = 0, always_vague: bool = False):
        self.fail_batches = fail_batches
        self.plan_target = 120
        self.tool_invocations = 0
        self.calls: list[str] = []

    def tool_model(self):
        return FakeToolModel(self)

    def structured(self, schema, messages):
        self.calls.append(schema.__name__)
        text = "\n".join(m.content for m in messages if isinstance(m, HumanMessage))
        return getattr(self, f"_{schema.__name__}")(text)

    # --------------------------------------------------------------
    def _ClarityAssessment(self, text):
        req = re.search(r"Hiring request: (.*)", text).group(1)
        answers = re.findall(r"^A: (.*)$", text, re.M)
        real = [a for a in answers if a.strip().lower() not in VAGUE]
        if "engineer, texas" in req.lower():
            if not real:
                return ClarityAssessment(
                    is_clear=False, reasons=["'Engineer' spans several fields", "'Texas' is a whole state"],
                    questions=["Which kind of engineer: software, civil, mechanical or electrical?",
                               "Whole state of Texas or one metro (Austin, Dallas, Houston)?"],
                    role="Engineer", location_text="Texas", country="us")
            return ClarityAssessment(is_clear=True, role="Software Engineer", location_text="Austin, TX",
                                     country="us", assumptions=[])
        if "zz" in req.lower():  # unmappable location
            return ClarityAssessment(is_clear=False, questions=["Which country?"], role="Analyst",
                                     location_text="", country=None)
        role, _, loc = req.partition(",")
        country = "in" if "bangalore" in loc.lower() else "gb"
        return ClarityAssessment(is_clear=True, role=role.strip(), location_text=loc.strip(), country=country)

    def _SearchPlan(self, text):
        role = re.search(r"Role: (.*)", text).group(1).strip()
        where = re.search(r"Location: (.*?) \(country", text).group(1)
        where = "" if where == "(whole country)" else where
        return SearchPlan(title_variants=[role, f"{role} II"], broader_titles=[role.split()[-1]],
                          country="gb", where=where, max_days_old=30, target_postings=self.plan_target,
                          rationale="fake")

    def _BatchExtraction(self, text):
        if self.fail_batches > 0:
            self.fail_batches -= 1
            raise RuntimeError("malformed JSON from model")
        posts = json.loads(text)
        out = []
        for p in posts:
            d = p["description"].lower()
            skills = [s for s in ["SQL", "Postgres", "PostgreSQL", "python", "Power BI", "Excel", "Tableau"]
                      if s.lower() in d]
            out.append(PostingExtraction(posting_id=p["id"], relevant="sales" not in p["title"].lower(),
                                         skills=skills, seniority="mid"))
        return BatchExtraction(postings=out)

    def _BriefDraft(self, text):
        stats = json.loads(text.split("STATS JSON:\n", 1)[1])
        top = [s["skill"] for s in stats["skills"]["top"]] or ["SQL", "Excel", "Python"]
        return BriefDraft(
            summary=f"{stats['n_relevant']} relevant postings were found. Demand is steady.",
            insights=[{"statement": f"{stats['n_relevant']} relevant postings.", "stat_ref": "volume"},
                      {"statement": f"{stats['salary']['pct_disclosed']}% disclose pay.", "stat_ref": "pay_disclosure"},
                      {"statement": f"Top skill is {top[0]}.", "stat_ref": "skills"},
                      {"statement": "Median pay is as shown.", "stat_ref": "salary"}],
            suggested_title="Data Analyst", lead_skills=(top + ["Made-up Skill"])[:4],
            hiring_outlook="Competitive", outlook_reason="Many recent postings from many employers.")


def make_backend(n_per_call: int = 80, seed: int = 0, fail: Exception | None = None,
                 partial_error: bool = False, where_counts: dict | None = None):
    """Synthetic Adzuna-shaped postings with duplicates, hourly pay, estimates and gaps."""
    rng = random.Random(seed)
    calls = []
    descs = ["Strong SQL and Postgres skills, Power BI dashboards.", "PostgreSQL, python, Excel reporting.",
             "Excel and Tableau. Remote friendly.", "Stakeholder work, SQL, hybrid working."]

    def backend(*, title, country, where="", max_days_old=30, max_results=100):
        calls.append({"title": title, "where": where, "max_days_old": max_days_old})
        if fail:
            raise fail
        n = n_per_call if where_counts is None else where_counts.get((where, max_days_old), where_counts.get("default", 0))
        n = min(n, max_results)
        now = datetime.now(timezone.utc)
        out = []
        for i in range(n):
            pid = f"adzuna-{country}-{abs(hash((title, where, i))) % 10_000_000}"
            kind = i % 5
            smin = smax = None
            predicted = False
            if kind == 0:
                smin, smax = 45000 + rng.randint(0, 20000), 60000 + rng.randint(0, 20000)
            elif kind == 1:
                smin, smax = 20.0, 28.0          # hourly figure
            elif kind == 2:
                smin, smax, predicted = 52000, 52000, True   # job-board estimate
            out.append({
                "id": pid, "source": "fake", "title": ("Sales " if i % 17 == 0 else "") + title + f" ({TEAMS[i % 5]})",
                "company": f"Company {i % 12}", "location": f"{where or 'UK'} area {i % 7}", "area": [],
                "created": (now - timedelta(days=i % 40)).isoformat(),
                "description": descs[i % 4], "salary_min": smin, "salary_max": smax,
                "salary_is_predicted": predicted, "contract_type": "permanent", "contract_time": "full_time",
                "category": "IT", "url": "https://example.com", "country": country,
            })
        # one re-post of the same ad under a new id
        if out:
            dup = dict(out[0]); dup["id"] = out[0]["id"] + "-repost"; out.append(dup)
        return {"postings": out, "total_available": n,
                "error": "page 2 failed: timeout" if partial_error else None}

    backend.calls = calls
    return backend
