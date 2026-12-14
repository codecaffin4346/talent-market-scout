"""Command-line runner.

    python -m scout.cli "Data Analyst, Bangalore"
    python -m scout.cli "Engineer, Texas" --save samples/ambiguous_engineer_texas
    python -m scout.cli "Nurse, Leeds" --approve-plan --currency GBP
    python -m scout.cli "Engineer, Texas" --answers "Software engineer" "Austin metro"   # non-interactive
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .graph import build_graph
from .runner import new_config, save_run, step

LABELS = {
    "intake": "Reading request", "assess_request": "Checking the request is clear",
    "clarify": "Got your answers", "plan": "Planning the search", "review_plan": "Plan reviewed",
    "fetch_agent": "Model choosing searches", "fetch_tools": "Calling the jobs API",
    "check_coverage": "Counting relevant postings", "broaden": "Too few postings: broadening the search",
    "prepare_analysis": "Preparing batches", "analyse_batch": "Analysed a batch",
    "aggregate": "Computing pay, skills and demand", "write_brief": "Writing the brief",
    "remember": "Saving preferences",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--seniority")
    ap.add_argument("--work-mode", choices=["remote", "hybrid", "on-site"])
    ap.add_argument("--currency", help="ISO code for pay figures, e.g. USD")
    ap.add_argument("--approve-plan", action="store_true", help="Pause to approve/edit the search plan")
    ap.add_argument("--answers", nargs="*", help="Pre-supplied answers to clarifying questions (one per question)")
    ap.add_argument("--user-id", default="default")
    ap.add_argument("--save", help="Directory to write brief.json, brief.md, questions.md")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    app, cfg = build_graph(), new_config()
    start = {"request": a.request, "user_id": a.user_id, "approve_plan": a.approve_plan}
    for k in ("seniority", "work_mode", "currency"):
        if getattr(a, k):
            start[k] = getattr(a, k)
    progress = lambda n: print(f"  · {LABELS.get(n, n)}", file=sys.stderr)  # noqa: E731

    print(f"Thread {cfg['configurable']['thread_id']}", file=sys.stderr)
    r = step(app, cfg, start=start, on_node=progress)
    while r["status"] == "interrupt":
        p = r["payload"]
        if p["type"] == "clarify":
            print("\nI need a little more detail:")
            if a.answers is not None:
                answers = a.answers[: len(p["questions"])]
                for q, ans in zip(p["questions"], answers):
                    print(f"  {q}\n  > {ans}")
                a.answers = a.answers[len(p["questions"]):]   # leftovers feed a second round
            else:
                answers = [input(f"  {q}\n  > ").strip() for q in p["questions"]]
            r = step(app, cfg, resume=answers, on_node=progress)
        else:  # approve_plan
            print("\nProposed search plan:\n" + json.dumps(p["plan"], indent=2))
            ans = input("Enter = approve · JSON = edit fields · text = describe a change\n> ").strip()
            try:
                resume = json.loads(ans) if ans.startswith("{") else ans
            except json.JSONDecodeError:
                resume = ans
            r = step(app, cfg, resume=resume, on_node=progress)

    state = r["state"]
    print("\n" + state["brief_markdown"])
    if a.save:
        out = save_run(state, a.save)
        print(f"Saved to {out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
