"""Produce the two required sample runs with real API calls.

    python scripts/run_samples.py

Writes samples/clear_data_analyst_bangalore/ and samples/ambiguous_engineer_texas/.
The ambiguous run answers the clarifying questions from ANSWERS below so it is
reproducible; the questions the agent asked are saved alongside the brief.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scout.graph import build_graph  # noqa: E402
from scout.runner import new_config, save_run, step  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "samples"
RUNS = [
    ("clear_data_analyst_bangalore", "Data Analyst, Bangalore", []),
    ("ambiguous_engineer_texas", "Engineer, Texas",
     ["Software engineer (backend / full-stack)", "Austin metro area"]),
]


def main() -> None:
    app = build_graph()
    for folder, request, answers in RUNS:
        print(f"\n=== {request} ===")
        cfg = new_config()
        r = step(app, cfg, start={"request": request}, on_node=lambda n: print("  ·", n))
        pending = list(answers)
        while r["status"] == "interrupt":
            qs = r["payload"]["questions"]
            reply = [pending.pop(0) if pending else "use your best judgement" for _ in qs]
            for q, a in zip(qs, reply):
                print(f"  Q: {q}\n  A: {a}")
            r = step(app, cfg, resume=reply, on_node=lambda n: print("  ·", n))
        out = save_run(r["state"], ROOT / folder)
        print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
