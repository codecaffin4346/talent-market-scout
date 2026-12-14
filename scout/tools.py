"""Jobs API access, exposed to the model as a LangChain tool.

The tool returns the full normalised postings to the graph (the fetch_tools node
stores them in state) but only a compact summary goes back into the model's
context, so a 300-posting search does not blow up the prompt.
"""
from __future__ import annotations

import html
import logging
import re
import time
from typing import Any, Callable, Optional

import httpx
from langchain_core.tools import tool

from .config import settings

log = logging.getLogger(__name__)

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50
_TAG = re.compile(r"<[^>]+>")


class JobsAPIError(RuntimeError):
    """Raised for errors that retrying will not fix (bad keys, bad country)."""


def _clean(text: Optional[str]) -> str:
    return html.unescape(_TAG.sub("", text or "")).strip()


def _to_float(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def normalise_adzuna(raw: dict, country: str) -> dict:
    """Map one Adzuna result onto our flat posting schema."""
    loc = raw.get("location") or {}
    return {
        "id": f"adzuna-{country}-{raw.get('id')}",
        "source": "adzuna",
        "title": _clean(raw.get("title")),
        "company": _clean((raw.get("company") or {}).get("display_name")) or "Unknown",
        "location": _clean(loc.get("display_name")),
        "area": loc.get("area") or [],
        "created": raw.get("created"),
        "description": _clean(raw.get("description"))[:1200],
        "salary_min": _to_float(raw.get("salary_min")),
        "salary_max": _to_float(raw.get("salary_max")),
        # Adzuna fills salary with its own *estimate* when the ad has none.
        # Predicted values must not count as "disclosed pay".
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_type": raw.get("contract_type"),
        "contract_time": raw.get("contract_time"),
        "category": (raw.get("category") or {}).get("label"),
        "url": raw.get("redirect_url"),
        "country": country,
    }


def _get_with_retry(client: httpx.Client, url: str, params: dict, attempts: int = 4) -> dict:
    """GET with exponential backoff on timeouts, 429 and 5xx. 4xx auth errors fail fast."""
    delay = 1.0
    last: Exception | None = None
    for i in range(attempts):
        try:
            r = client.get(url, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("Retry-After", delay))
                last = RuntimeError(f"HTTP {r.status_code}")
                log.warning("Adzuna %s, retrying in %.1fs", r.status_code, wait)
                time.sleep(min(wait, 20))
                delay *= 2
                continue
            if r.status_code in (400, 401, 403, 404):
                raise JobsAPIError(f"Adzuna HTTP {r.status_code}: {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last = e
            log.warning("Adzuna network error %s, retrying in %.1fs", e, delay)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"Adzuna unavailable after {attempts} attempts: {last}")


def adzuna_search(*, title: str, country: str, where: str = "", max_days_old: int = 30,
                  max_results: int = 100) -> dict:
    """Paginate Adzuna. Returns postings plus any error, never raises for transient failures."""
    if not (settings.adzuna_app_id and settings.adzuna_app_key):
        raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)")
    pages = max(1, min(settings.max_pages_per_call, -(-max_results // RESULTS_PER_PAGE)))
    postings: list[dict] = []
    total = 0
    error = None
    with httpx.Client(timeout=httpx.Timeout(15.0, connect=10.0)) as client:
        for page in range(1, pages + 1):
            params = {
                "app_id": settings.adzuna_app_id, "app_key": settings.adzuna_app_key,
                "what": title, "results_per_page": RESULTS_PER_PAGE,
                "max_days_old": max_days_old, "content-type": "application/json",
            }
            if where:
                params["where"] = where
            try:
                data = _get_with_retry(client, ADZUNA_URL.format(country=country, page=page), params)
            except JobsAPIError:
                raise
            except Exception as e:  # keep what we have, report the rest
                error = f"page {page} of '{title}' failed: {e}"
                break
            total = int(data.get("count") or 0)
            batch = [normalise_adzuna(r, country) for r in data.get("results", [])]
            postings.extend(batch)
            if len(batch) < RESULTS_PER_PAGE or len(postings) >= max_results:
                break
    return {"postings": postings[:max_results], "total_available": total, "error": error}


# Swappable backend so tests (and a future second source) can plug in.
_backend: Callable[..., dict] = adzuna_search


def set_jobs_backend(fn: Callable[..., dict]) -> None:
    global _backend
    _backend = fn


@tool
def search_jobs(title: str, country: str, where: str = "", max_days_old: int = 30,
                max_results: int = 100) -> dict:
    """Search live job postings.

    Args:
        title: Job title keywords, e.g. "data analyst". One title variant per call.
        country: Two-letter jobs-API country code, e.g. "in", "us", "gb".
        where: City/region to filter on, e.g. "Bangalore". Empty string = whole country.
        max_days_old: Only postings newer than this many days.
        max_results: Up to how many postings to return (max 250 per call).
    """
    max_results = max(1, min(int(max_results), 250))
    return _backend(title=title, country=country, where=where,
                    max_days_old=max_days_old, max_results=max_results)


TOOLS = [search_jobs]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
