"""Render a MarketBrief dict as Markdown a CSM can paste into an email or doc."""
from __future__ import annotations


def _money(v, ccy: str) -> str:
    if v is None:
        return "n/a"
    return f"{ccy} {v:,.0f}"


def render_markdown(b: dict, attempt_log: list[dict] | None = None) -> str:
    rec, sal, out, rn, st = b["recommendations"], b["recommendations"]["salary_band"], \
        b["hiring_outlook"], b["run_notes"], b["stats"]
    lines = [
        f"# Talent Market Brief: {b['role']} in {b['location']}",
        f"_Generated {b['generated_at']} from {rn['postings_relevant']} relevant job postings "
        f"({rn['postings_analysed']} analysed)._",
        "",
        "## Summary", b["summary"], "",
        f"## Hiring outlook: **{out['rating']}**", out["reason"], "",
        "## Insights",
        "| # | Insight | Confidence | Postings |", "|---|---|---|---|",
    ]
    for i, ins in enumerate(b["insights"], 1):
        lines.append(f"| {i} | {ins['statement']} | {ins['confidence']} | {ins['n_postings']} |")
    lines += ["", "## Recommendations",
              f"- **Job title:** {rec['job_title']}",
              f"- **Salary band (annual, {sal['currency']}):** "
              + (f"{_money(sal['low'], sal['currency'])} to {_money(sal['high'], sal['currency'])}, "
                 f"median {_money(sal['median'], sal['currency'])} (from {sal['n_postings']} postings that disclose pay)"
                 if sal["median"] is not None else f"not enough data. {sal['note']}"),
              f"- **Lead the JD with:** {', '.join(rec['lead_skills']) or 'n/a'}", ""]

    # Evidence tables
    if st.get("skills", {}).get("top"):
        lines += ["## Evidence", "### Top skills (counted once per posting)", "| Skill | Postings | % |", "|---|---|---|"]
        lines += [f"| {s['skill']} | {s['postings']} | {s['pct']}% |" for s in st["skills"]["top"][:10]]
    if st.get("employers", {}).get("top"):
        lines += ["", "### Top hiring employers", "| Employer | Postings |", "|---|---|"]
        lines += [f"| {e['name']} | {e['postings']} |" for e in st["employers"]["top"][:8]]
    s = st.get("salary", {})
    if s:
        lines += ["", "### Pay data",
                  f"- {s.get('n', 0)} of {st.get('n_relevant', 0)} relevant postings disclose pay ({s.get('pct_disclosed', 0)}%).",
                  f"- {s.get('n_adzuna_predicted_excluded', 0)} job-board salary *estimates* were excluded.",
                  f"- {s.get('n_non_annual', 0)} hourly/daily/monthly figures were annualised "
                  "(hour x2080, day x230, month x12)."]
        if s.get("n_converted_currency"):
            lines.append(f"- {s['n_converted_currency']} figures were converted with static FX rates.")
    r = st.get("recency", {})
    if r.get("n"):
        lines += [f"- Recency: median posting age {r['median_age_days']} days; "
                  f"{r['pct_last_7d']}% posted in the last 7 days."]

    lines += ["", "## Run notes", f"- **Request:** {rn['request']}"]
    if rn["questions_asked"]:
        lines.append("- **Clarifying questions:**")
        lines += [f"  - Q: {q}  \n    A: {a}" for q, a in zip(rn["questions_asked"], rn["answers_given"])]
    else:
        lines.append("- **Clarifying questions:** none (request was clear)")
    p = rn["search_plan"]
    lines += [f"- **Final search plan:** titles {p['title_variants']}, where '{p['where'] or 'whole country'}' "
              f"({p['country']}), last {p['max_days_old']} days",
              f"- **Postings:** {rn['postings_fetched']} fetched, {rn['postings_analysed']} analysed after "
              f"dedupe, {rn['postings_relevant']} judged relevant, {rn['batches']} analysis batch(es)"]
    for a in attempt_log or []:
        lines.append(f"  - Attempt {a['attempt'] + 1}: {a['unique_postings']} unique postings, "
                     f"{a['title_relevant']} with matching titles, {a['duplicates_removed']} duplicates removed")
    if rn["assumptions"]:
        lines.append("- **Assumptions:**")
        lines += [f"  - {x}" for x in rn["assumptions"]]
    if rn["warnings"]:
        lines.append("- **Warnings:**")
        lines += [f"  - {x}" for x in rn["warnings"]]
    lines += ["", "_Confidence: High = 30+ consistent postings; Medium = 10-29, or 30+ with mixed data; "
              "Low = under 10. Outlook uses demand-side signals only (job ads), not candidate supply._"]
    return "\n".join(lines) + "\n"
