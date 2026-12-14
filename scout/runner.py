"""Small helpers shared by the CLI, the web UI, the sample script and tests."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from langgraph.types import Command


def new_config(thread_id: Optional[str] = None) -> dict:
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}, "recursion_limit": 60}


def step(app, config: dict, *, start: Optional[dict] = None, resume: Any = None,
         on_node: Optional[Callable[[str], None]] = None) -> dict:
    """Run until the graph pauses or finishes.

    Returns {"status": "interrupt", "payload": {...}} or {"status": "done", "state": {...}}.
    on_node(name) is called as each node completes (for progress display).
    """
    arg = start if start is not None else Command(resume=resume)
    for update in app.stream(arg, config, stream_mode="updates"):
        if on_node:
            for name in update:
                if name != "__interrupt__":
                    on_node(name)
    snap = app.get_state(config)
    pending = [i for t in snap.tasks for i in (t.interrupts or [])]
    if pending:
        return {"status": "interrupt", "payload": pending[0].value}
    return {"status": "done", "state": snap.values}


def save_run(state: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False))
    (out / "brief.md").write_text(state["brief_markdown"])
    qa = state.get("qa_log", [])
    (out / "questions.md").write_text(
        "# Clarifying questions\n\n" + ("\n".join(f"- **Q:** {x['question']}\n  **A:** {x['answer']}" for x in qa)
                                         if qa else "None: the request was clear and went straight through.\n"))
    return out
