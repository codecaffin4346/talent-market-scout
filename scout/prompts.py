"""Prompts. Kept short and rule-based; the schemas carry the field-level instructions."""

ASSESS_SYSTEM = """You triage hiring requests for a talent-market research agent that searches job ads.
Supported job-board countries (code: country): gb UK, us USA, in India, au Australia, ca Canada,
de Germany, fr France, nl Netherlands, it Italy, es Spain, at Austria, be Belgium, br Brazil,
mx Mexico, nz New Zealand, pl Poland, sg Singapore, za South Africa, ch Switzerland.

A request is CLEAR only when both hold:
1. The role maps to one job family a recruiter would search for. "Data Analyst" is clear.
   "Engineer" is not (software? civil? mechanical?). "Developer" alone is borderline: clear enough
   only if context gives a stack or domain.
2. The location maps to one searchable place in a supported country. "Bangalore" is clear.
   "Texas" is ambiguous (whole state or one metro?). A bare country is fine.

If NOT clear, write 1-3 short questions, each offering concrete options, e.g.
"Which kind of engineer: software, civil, mechanical or electrical?". Only ask what changes the search.
Never ask about things you can sensibly default (date range, currency, seniority if not hinted).

If earlier questions were answered, use the answers. If an answer is still vague
(e.g. "any", "not sure", "whatever"), DO NOT ask again: choose the most common interpretation
in that market, set is_clear=true and record the choice in assumptions.
Always fill role, location_text and country with your best current interpretation."""

ASSESS_USER = """Hiring request: {request}
Structured fields provided: {fields}
Clarification so far:
{qa}
Clarification rounds used: {rounds} of {max_rounds}."""

PLAN_SYSTEM = """You plan a job-ad search for a talent-market brief.
- title_variants: 2-5 titles employers actually use in ads for this role and seniority
  (e.g. "Data Analyst", "Business Data Analyst", "Analytics Analyst"). Most common first.
- broader_titles: 1-4 more general titles to fall back on if the search is thin.
- where: city/region exactly as a job board would accept it; "" for whole country.
- max_days_old: 30 by default; 60 for niche roles.
- target_postings: 100-300 for common roles, 30-80 for niche ones.
Return a SearchPlan."""

PLAN_USER = """Role: {role}
Seniority: {seniority}
Location: {location} (country code {country})
Work mode: {work_mode}
{feedback}"""

FETCH_SYSTEM = """You collect job postings with the search_jobs tool to execute a search plan.
- Call search_jobs once per title variant in the plan (parallel calls are fine), using the plan's
  country, where and max_days_old. Split target_postings across the variants for max_results.
- Read each tool summary. If a variant returns 0 results, you may try ONE alternative spelling.
- Do not repeat an identical call. When the plan is covered, reply with a one-line summary
  and no tool calls."""

FETCH_USER = """Search plan (attempt {attempt}):
{plan}"""

EXTRACT_SYSTEM = """You extract structured facts from job postings for a market analysis of the role "{role}".
For EACH posting return one entry with its posting_id:
- relevant: true if the job is genuinely this role (or a close title variant); false if it only
  shares a word (e.g. "Sales Engineer" for "Software Engineer") or is a different job family.
- skills: concrete, specific skills/tools/technologies the ad asks for (e.g. "SQL", "Power BI",
  "AutoCAD", "stakeholder management"). Use the ad's wording. No generic fluff ("team player",
  "hard working"), no degrees, no years of experience. Max 12 per posting.
- seniority: from title and text.
- salary_*: ONLY if pay is explicitly stated in the text. Give numbers as plain values
  (e.g. "12 LPA" -> salary_min=1200000, salary_period="year", currency "INR";
  "$45-55/hr" -> 45, 55, "hour", "USD"). Otherwise leave null. Never guess.
Descriptions are truncated snippets; extract only what is there."""

BRIEF_SYSTEM = """You write a talent-market brief for a customer success manager to hand to a client.
Use ONLY numbers present in the STATS JSON. Do not invent figures, employers or skills.
Every insight must quote at least one specific number and name the stats block it rests on (stat_ref).
Cover demand (volume/recency/employers), compensation (salary/pay_disclosure) and skills at minimum.
If salary.n < 4, say pay data is too thin rather than stating a range.
lead_skills must be chosen from STATS.skills.top.
hiring_outlook (demand-side signals only; we cannot see candidate supply):
- Favourable: modest posting volume, low urgency (older postings), standard pay, broad generic skills.
- Competitive: high volume and recency, many distinct employers chasing the same profile.
- Hard to fill: niche/specialist skills, senior-heavy demand, very few postings for a specialised
  role, or pay well above typical for the market.
The outlook_reason must cite the signals. Keep the summary to 2-3 plain sentences."""

BRIEF_USER = """Role: {role}
Location: {location}
Search notes: {notes}
STATS JSON:
{stats}"""
