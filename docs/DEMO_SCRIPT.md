# Demo walkthrough script (2–3 min)

**Setup before recording:** have `.env` filled in, run `streamlit run app.py`, and open `scout/graph.py` and `scout/nodes.py` in your editor.

**0:00 – Intro (15s).** "This is a Talent Market Scout: a LangGraph agent that turns a hiring request into a market brief built from live Adzuna postings, with a pause to ask the user for anything it needs."

**0:15 – Graph (40s).** Open `graph.py`. "Each step is a node, and there are two conditional edges for the two decisions. `route_clarity` sends unclear requests to `clarify`, which pauses with `interrupt()`. `route_enough` sends thin results to `broaden`, at most twice. The fetch step is a loop: the model has `search_jobs` bound as a tool and decides which calls to make. Analysis fans out with `Send`, one parallel branch per batch of 50, and the branches join at `aggregate`." Show `state.py`: "The reducers on postings and batch_results let retries and parallel branches add to state without overwriting each other."

**0:55 – Run the ambiguous case (50s).** In the UI type `Engineer, Texas` and point out that it paused with two questions. Answer "software" and "Austin". "Resuming sends `Command(resume=answers)` on the same thread id, and the MemorySaver checkpoint lets it continue exactly where it stopped." Show the brief.

**1:45 – Brief and design choice (40s).** Point at an insight's confidence and posting count. "The LLM never does arithmetic. It extracts skills and pay from each posting, Python computes medians and counts, and code attaches the confidence tag from the evidence count. Adzuna's predicted salaries are excluded, and hourly pay is annualised." Scroll to the run notes: questions, attempts, assumptions.

**2:25 – Robustness and wrap-up (20s).** "Structured output retries with the validation error fed back, then switches to a fallback model. The API client backs off on rate limits. There are 23 offline tests with a fake LLM and fake jobs API, covering more than 200 postings, thin markets, vague answers and API failures. The main limitation is that ads show demand, not supply, so the outlook is a demand-side judgement."

### Likely interview questions to prepare
- Why does `clarify` re-run from the top on resume? *An interrupted node restarts, so anything before `interrupt()` has to be side-effect free.*
- What happens if they answer vaguely? *After `SCOUT_MAX_CLARIFY_ROUNDS` the agent proceeds and logs an assumption.*
- Why not let the LLM compute the median? *It's unreliable, and it would break traceability. `stats.salary.posting_ids` lists the exact ads behind the band.*
- How do confidence thresholds work? *30 or more consistent postings is High, 10–29 or mixed data is Medium, under 10 is Low. They live in `analytics.confidence` and `evidence_for`.*
- How would you scale it? *A persistent checkpointer, caching Adzuna responses per (title, where, day), and a smaller model for batch extraction.*
