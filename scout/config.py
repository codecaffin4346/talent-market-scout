"""Settings, read from the environment (.env) once."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "openai:gpt-4.1-mini")
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "")
    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "")
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "")

    min_postings: int = _int("SCOUT_MIN_POSTINGS", 25)       # "enough postings?" threshold
    max_retries: int = _int("SCOUT_MAX_RETRIES", 2)          # broaden-and-refetch attempts
    max_clarify_rounds: int = _int("SCOUT_MAX_CLARIFY_ROUNDS", 2)
    max_tool_rounds: int = _int("SCOUT_MAX_TOOL_ROUNDS", 3)  # model<->tool loops per attempt
    max_pages_per_call: int = _int("SCOUT_MAX_PAGES", 5)     # 50 results/page
    batch_size: int = _int("SCOUT_BATCH_SIZE", 50)           # postings per LLM analysis batch
    max_postings: int = _int("SCOUT_MAX_POSTINGS", 600)      # hard cap to bound cost

    # Approximate FX to USD, used only when the user asks for a currency other than
    # the local one. Static on purpose (reproducible runs); flagged in the brief.
    fx_to_usd: dict = field(default_factory=lambda: {
        "USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.012, "AUD": 0.66, "CAD": 0.73,
        "BRL": 0.18, "MXN": 0.055, "NZD": 0.60, "PLN": 0.25, "SGD": 0.75, "ZAR": 0.055,
        "CHF": 1.13,
    })


settings = Settings()
