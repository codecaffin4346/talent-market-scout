# Sample runs

Generated with real Adzuna + LLM calls by:

```bash
python scripts/run_samples.py
```

| Folder | Request | Path through the graph |
|---|---|---|
| `clear_data_analyst_bangalore/` | `Data Analyst, Bangalore` | clear → no pause → straight to brief |
| `ambiguous_engineer_texas/` | `Engineer, Texas` | unclear → **pause** with clarifying questions → resumed with answers → brief |

Each folder has `brief.json`, `brief.md` and `questions.md` (the questions the agent asked and the answers given).
