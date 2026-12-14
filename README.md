# Talent Market Scout Agent

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request such as `"Data Analyst, Bangalore"` into an evidence-backed market brief. The brief says how many jobs are open, what they pay, which skills employers ask for, and how hard the role will be to fill. Every number in it comes from live job postings (Adzuna API).

```
$ python -m scout.cli "Engineer, Texas"
I need a little more detail:
  Which kind of engineer: software, civil, mechanical or electrical?
  > software
  Whole state of Texas or one metro (Austin, Dallas, Houston)?
  > Austin
  · Planning the search · Model choosing searches · Calling the jobs API · ...
# Talent Market Brief: Software Engineer in Austin, TX
```

## What it does

1. **Intake.** Reads the request and optional fields (seniority, work mode, currency), and loads remembered preferences.
2. **Clarify (human-in-the-loop).** An LLM decides whether the role and location can be searched as given. If not, the graph **pauses with `interrupt()`** and shows 1–3 targeted questions, then **resumes with `Command(resume=answers)`** on the same thread. Vague answers don't loop forever: after 2 rounds it continues on its best interpretation and records that as an assumption.
3. **Plan.** The LLM writes a structured `SearchPlan` (title variants, broader fallback titles, location, date window, target count). An optional **second pause** lets you approve the plan, edit its JSON, or describe a change in words.
4. **Fetch (tool calling).** The model has the `search_jobs` `@tool` bound and chooses which calls to make, often in parallel, one per title variant. A custom tool node runs them, stores the full postings in state (deduped by id), and gives the model only a compact summary.
5. **Enough postings?** If fewer than 25 postings have relevant titles after dedupe, the graph **broadens and fetches again, at most twice.** The first retry adds broader titles and doubles the date window. The second drops the city filter. After that it continues with what it has, and the brief says so.
6. **Analyse in parallel batches.** Postings are split into batches of 50 and sent with LangGraph's **`Send` API** to parallel `analyse_batch` nodes. Each batch gets one structured LLM call that extracts relevance, skills, seniority and any pay stated in the text.
7. **Aggregate in code.** Pure Python computes the volume, recency, top employers, salary median and middle 50% (annualised, in one currency) and the share of postings that disclose pay. Skills are counted once per posting, with variants like Postgres and PostgreSQL merged.
8. **Write the brief.** The LLM writes a `BriefDraft` (Pydantic) from the stats only. Code then attaches each insight's **posting count and confidence tag** deterministically, drops any lead skill not in the data, and renders **JSON + Markdown**.
9. **Remember.** A LangGraph **Store** saves the user's currency preference for future runs.

## The graph

```mermaid
graph TD;
  START([start]) --> intake --> assess_request
  assess_request -. unclear .-> clarify[/"clarify ⏸ interrupt()"/]
  clarify --> assess_request
  assess_request -. clear .-> plan
  plan -. approve_plan=true .-> review_plan[/"review_plan ⏸ (optional)"/]
  review_plan -. edit in words .-> plan
  review_plan -. approved .-> fetch_agent
  plan -. otherwise .-> fetch_agent
  fetch_agent -. tool calls .-> fetch_tools --> fetch_agent
  fetch_agent -. done .-> check_coverage
  check_coverage -. "too few & retries left" .-> broaden --> fetch_agent
  check_coverage -. "enough / retries used" .-> prepare_analysis
  prepare_analysis -. "Send × N" .-> analyse_batch --> aggregate
  prepare_analysis -. no postings .-> aggregate
  aggregate --> write_brief --> remember --> END([end])
```

There are two required routing decisions, and both are conditional edges: `route_clarity` decides between clarifying and skipping, and `route_enough` decides between broadening and analysing. The auto-generated diagram is in `docs/graph.mmd`.

### State, field by field (`scout/state.py`)

| Field | Written by | Purpose |
|---|---|---|
| `request`, `role`, `location`, `seniority`, `work_mode`, `currency`, `user_id` | input / `intake` / `assess_request` | The hiring request, refined into structured fields |
| `country` | `assess_request` | Adzuna country code |
| `is_clear`, `clarify_questions`, `clarify_rounds` | `assess_request` / `clarify` | Drive the clarify decision and cap the pauses |
| `qa_log` *(append)* | `clarify` | Every question asked and the answer given, for the run notes |
| `assumptions`, `warnings` *(append)* | many | Anything decided without the user, plus degradations, all shown in the brief |
| `plan`, `approve_plan`, `plan_feedback` | `plan` / `review_plan` / `broaden` | The current search plan and the optional approval pause |
| `fetch_messages`, `tool_rounds` | `fetch_agent` / `fetch_tools` | Scratchpad for the tool-calling loop, reset on each attempt, with a capped number of rounds |
| `postings` *(merge by id)* | `fetch_tools` | All postings fetched across attempts, never double counted |
| `attempt`, `attempt_log` *(append)* | `broaden` / `check_coverage` | Retry counter and per-attempt coverage, which drive the "enough?" decision |
| `api_errors` *(append)* | `fetch_tools` | API failures. A `fatal:` error (bad key) skips the pointless retries |
| `batch_results` *(append)* | `analyse_batch` (parallel) | Per-batch LLM extractions, merged by the reducer |
| `stats` | `aggregate` | Every number the brief is allowed to cite |
| `brief`, `brief_markdown` | `write_brief` | Final outputs |

Fields marked *append* or *merge* have reducers, so parallel branches and retry loops add to them instead of overwriting.

## Setup

```bash
git clone <this repo> && cd talent-market-scout
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then fill in the keys
```

You need:
- **Adzuna**: a free `app_id` and `app_key` from https://developer.adzuna.com/
- **An LLM key.** Set `LLM_MODEL` to any LangChain `init_chat_model` string, for example `openai:gpt-4.1-mini` or `anthropic:claude-sonnet-4-5`, and add the matching API key. `LLM_FALLBACK_MODEL` is optional.

## Run

```bash
# CLI (interactive pauses)
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas" --save samples/my_run
python -m scout.cli "Nurse, Leeds" --approve-plan --currency USD

# Web UI (handles both pauses)
streamlit run app.py

# Regenerate the two sample runs
python scripts/run_samples.py

# Tests: fully offline, with a fake LLM and fake jobs API
pytest -q
```

**Deploy:** push to GitHub, then create an app on Streamlit Community Cloud pointing at `app.py`. Paste the `.env` values into the app's *Secrets* as top-level keys (Streamlit exposes those as environment variables).

## Design decisions

- **The LLM extracts and the code counts.** The model reads postings (skills, relevance, pay stated in the text) and writes prose. Medians, percentiles, shares and counts are computed in Python. That is how every number in the brief traces back to posting ids (`stats.salary.posting_ids`), and how the LLM is kept away from arithmetic, which it gets wrong.
- **Confidence is computed, not guessed.** Each insight names the stats block it rests on (`stat_ref`), and code attaches `n_postings` and the tag. **High** means 30 or more postings with consistent data. **Medium** means 10–29 postings, or 30 or more with mixed data (a salary IQR wider than 60% of the median, mostly non-annual pay, or no skill appearing in more than 15% of ads). **Low** means fewer than 10.
- **Salary hygiene.** Adzuna fills missing pay with its own *estimate* (`salary_is_predicted=1`). Those are excluded from both the median and the disclosure share. Hourly, daily and monthly figures are annualised (×2080, ×230, ×12). When the period isn't stated it is inferred from magnitude per currency. Placeholder values are dropped. Foreign-currency figures use static FX rates, and the brief flags them.
- **Tool output stays out of the prompt.** The model sees "87 postings returned, sample titles…" rather than 87 JSON blobs. That keeps the fetch loop cheap at 300 or more postings.
- **Every failure has a fallback.** Malformed structured output is retried with the validation error fed back, then sent to the fallback model. A batch that still fails is counted for volume but contributes no skills, and gets a warning. If the tool-calling model is down, deterministic calls (one per title) run instead. HTTP 429, 5xx and timeouts get exponential backoff. Bad keys fail fast and skip the retries. Zero postings produce an honest "no data" brief instead of a crash.

## Known limitations

- **Demand side only.** Job ads show demand but not candidate supply, so the hiring outlook is a judgement from demand signals (volume, recency, employer spread, seniority mix, pay). It is not a supply/demand ratio.
- **Truncated descriptions.** Adzuna returns snippets of about 500 characters, so skills listed further down an ad are missed. Skill shares are therefore lower bounds.
- **Low pay disclosure in some markets.** In India and the US many ads don't state pay, so salary bands often rest on a small share of postings. The tags and `pct_disclosed` make this visible.
- **Heuristics.** Inferring the pay period from magnitude, matching titles for the "enough?" check, and the static FX table are all heuristics, and can be wrong on edge cases.
- **Single source.** Only Adzuna is used, and it covers 19 countries. For a location outside them the agent asks, and if it still can't map one it defaults to the US and flags that in the brief.
- **Memory is in-process.** `MemorySaver` and `InMemoryStore` reset when the server restarts. A Postgres or SQLite checkpointer and store would be a drop-in change in `build_graph()`.

## Repo layout

```
scout/
  graph.py      # the StateGraph wiring: read this first
  state.py      # typed state + reducers
  nodes.py      # every node and routing function
  schemas.py    # Pydantic models (LLM outputs + final brief)
  tools.py      # Adzuna client + @tool search_jobs (retries, backoff, normalisation)
  analytics.py  # dedupe, salary normalisation, skill merging, aggregates, confidence
  llm.py        # model gateway: structured output with repair-retry + fallback
  prompts.py    # all prompts
  render.py     # Markdown renderer
  runner.py     # run-until-pause helper used by CLI, UI, tests
  cli.py        # command-line interface
app.py          # Streamlit UI
scripts/run_samples.py
samples/        # two sample runs (clear + ambiguous)
tests/          # offline tests: fake LLM + fake jobs API
docs/WRITEUP.md # one-page write-up
```
