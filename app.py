"""Minimal web UI that handles the human-in-the-loop pauses.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os

import streamlit as st

try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)):
            os.environ.setdefault(_k, str(_v))
except Exception:
    pass

from scout.cli import LABELS
from scout.graph import build_graph
from scout.runner import new_config, step

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_app():
    # One compiled graph per server process: the MemorySaver keeps paused threads and the
    # InMemoryStore keeps user preferences across runs for as long as the server lives.
    return build_graph()


app = get_app()
ss = st.session_state
ss.setdefault("result", None)
ss.setdefault("config", None)
ss.setdefault("log", [])


def run(**kw):
    with st.status("Working…", expanded=True) as status:
        def on_node(n):
            ss.log.append(LABELS.get(n, n))
            status.write(LABELS.get(n, n))
        try:
            ss.result = step(app, ss.config, on_node=on_node, **kw)
        except Exception as e:  # surface, don't crash the page
            ss.result = {"status": "error", "error": str(e)}
        status.update(label="Paused for your input" if ss.result["status"] == "interrupt" else "Done",
                      state="complete")


with st.sidebar:
    st.header("Options")
    user_id = st.text_input("User id (for remembered preferences)", "default")
    currency = st.text_input("Currency (optional, e.g. USD)", "")
    seniority = st.selectbox("Seniority", ["", "junior", "mid", "senior", "lead"])
    approve = st.checkbox("Let me approve the search plan before fetching")
    if ss.config:
        st.caption(f"Thread: `{ss.config['configurable']['thread_id']}`")

st.title("🔎 Talent Market Scout")
st.caption("Turn a hiring request into an evidence-backed market brief from live job postings.")

with st.form("request"):
    req = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  ·  Engineer, Texas")
    if st.form_submit_button("Run") and req.strip():
        ss.config, ss.log = new_config(), []
        start = {"request": req, "user_id": user_id, "approve_plan": approve}
        if currency.strip():
            start["currency"] = currency.strip().upper()
        if seniority:
            start["seniority"] = seniority
        run(start=start)

r = ss.result
if r and r["status"] == "error":
    st.error(f"Run failed: {r['error']}")

elif r and r["status"] == "interrupt":
    p = r["payload"]
    if p["type"] == "clarify":
        st.info(f"Before I search for **{p['request']}**, a quick question or two:")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"q{i}-{q}") for i, q in enumerate(p["questions"])]
            if st.form_submit_button("Continue"):
                run(resume=answers)
                st.rerun()
    else:
        st.info("Here is the search plan. Approve it, edit it, or describe a change.")
        edited = st.text_area("Plan (JSON, editable)", json.dumps(p["plan"], indent=2), height=260)
        change = st.text_input("…or describe a change in words (e.g. 'add Business Analyst, last 60 days')")
        c1, c2 = st.columns(2)
        if c1.button("Approve / use edited JSON", type="primary"):
            try:
                new = json.loads(edited)
                run(resume=True if new == p["plan"] else new)
            except json.JSONDecodeError:
                st.error("That JSON doesn't parse.")
            st.rerun()
        if c2.button("Revise with my comment") and change.strip():
            run(resume=change.strip())
            st.rerun()

elif r and r["status"] == "done":
    s = r["state"]
    b = s["brief"]
    o = b["hiring_outlook"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Relevant postings", b["run_notes"]["postings_relevant"])
    band = b["recommendations"]["salary_band"]
    m2.metric(f"Median pay ({band['currency']}/yr)", f"{band['median']:,.0f}" if band["median"] else "n/a")
    m3.metric("Hiring outlook", o["rating"])
    st.markdown(s["brief_markdown"])
    d1, d2 = st.columns(2)
    d1.download_button("Download brief.md", s["brief_markdown"], "brief.md")
    d2.download_button("Download brief.json", json.dumps(b, indent=2), "brief.json")
    with st.expander("Graph trace"):
        st.write(" → ".join(ss.log))
        st.json({"attempt_log": s.get("attempt_log"), "plan": s.get("plan")})
