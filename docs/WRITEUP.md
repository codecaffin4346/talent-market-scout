# Talent Market Scout: Write-up

## Architecture
The agent is one LangGraph `StateGraph` over a typed `ScoutState` (a TypedDict). Each node owns a few fields. Fields that are filled in parallel or across retries (`postings`, `batch_results`, `qa_log`, `assumptions`, `warnings`, `attempt_log`) have reducers, so they accumulate instead of overwriting. The flow is **intake → assess_request → (clarify ⏸) → plan → (review_plan ⏸) → fetch_agent ⇄ fetch_tools → check_coverage → (broaden ↺) → prepare_analysis → Send × N analyse_batch → aggregate → write_brief → remember**.

Three choices shape it:
1. **Routing decisions live in the graph.** `route_clarity` and `route_enough` are pure functions behind conditional edges, so each decision can be read and tested on its own. The broaden strategy is deterministic: retry 1 adds broader titles and doubles the date window, and retry 2 drops the city. A fixed order is easier to explain to a client than a model improvising.
2. **The LLM extracts and the code counts.** The model does the language work: judging clarity, planning titles, deciding which tool calls to make, pulling skills and stated pay out of messy ads, and writing prose. Python does the arithmetic: dedupe, annualising salaries, percentiles, skill counts once per posting with variants merged, and confidence tags. The brief-writing model only sees the aggregated stats and has to name the stats block behind each insight, so code can attach the posting count and confidence to it. Any recommended skill that isn't in the data is dropped.
3. **Tool calling with a thin model context.** `search_jobs` is a `@tool` bound to the model. A custom tool node stores the full postings in state, but the model only sees a one-line summary per call. That keeps the loop cheap even when 300 or more postings come back. Tool rounds are capped, and if the model fails there are deterministic calls to fall back on.

## Human-in-the-loop
The `clarify` node calls `interrupt({...questions})`. LangGraph saves a checkpoint (`MemorySaver`) under the run's `thread_id`, and the caller (CLI or Streamlit) shows the questions. Answers come back via `Command(resume=answers)` on the **same thread**. The node runs again from the top, `interrupt()` returns the answers this time, and they are added to `qa_log`. The edge then goes back to `assess_request`, which re-judges the request with the answers included. A vague answer may trigger one more round. After 2 rounds the agent continues on its best interpretation and writes that down as an assumption, so a user who answers "not sure" can't stall it. An optional second pause (`review_plan`) uses the same mechanism. You can approve the plan, send JSON edits that merge straight in, or describe a change in words, which sends the run back to `plan`. This uses a `Command(goto=...)` return.

## Failure modes (honest)
- **Outlook is demand-only.** Job ads show demand, not candidate supply, so "Hard to fill" is a judgement from demand signals. It is not a measured ratio.
- **Skills are under-counted.** Adzuna descriptions are truncated to about 500 characters, so anything listed lower in an ad is invisible. Shares are lower bounds.
- **Thin pay data.** Many Indian and US ads don't disclose pay, and Adzuna's own salary *estimates* are excluded on purpose, so the band can rest on 10–20% of postings. The confidence tag reflects that, but a client might still over-read the number.
- **Heuristics can misfire.** An unlabeled "50,000" in INR could be monthly or annual. Title matching for the "enough?" check can count "Data Analyst Intern" towards a senior search. FX rates are static.
- **LLM judgement varies.** Relevance flags and the clarity decision can differ between runs and models. Temperature is 0, and the outputs are validated against schemas, but they are not deterministic.
- **Memory is in-process.** Checkpoints and stored preferences are lost when the server restarts.

## What's next
Use a persistent Postgres checkpointer and Store. Add a second jobs source to reduce single-source bias. Fetch the full description for a sample of ads to make skill shares more accurate. Use posting velocity (new ads per week compared with a baseline) and repost rate as better time-to-hire proxies. Add evals: a small labelled set of postings to measure skill-extraction precision and recall and the accuracy of clarity decisions. Add a live FX API. Stream node progress into the UI and add a chart of the salary distribution.
