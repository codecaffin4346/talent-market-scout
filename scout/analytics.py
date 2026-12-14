"""Deterministic analytics: dedupe, salary normalisation, skill merging, aggregates.

The LLM *extracts* (skills, relevance, pay stated in text); this module does all the
*arithmetic*, so every number in the brief can be traced to posting ids.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable, Optional

from .config import settings
from .schemas import ADZUNA_COUNTRIES

# ------------------------------------------------------------------ dedupe
def _norm(s: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe(postings: Iterable[dict]) -> tuple[list[dict], int]:
    """Drop exact-id repeats and the same ad re-posted under a new id
    (same normalised title + company + location). Returns (kept, n_removed)."""
    seen_ids, seen_keys, out, n_in = set(), set(), [], 0
    for p in postings:
        n_in += 1
        key = (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")))
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out, n_in - len(out)


_STOP = {"and", "or", "the", "of", "a", "an", "in", "for", "to", "with", "&", "i", "ii", "iii",
         "senior", "junior", "sr", "jr", "lead", "mid", "level", "entry"}


def title_matches(title: str, variants: Iterable[str]) -> bool:
    """Cheap pre-analysis relevance check used by the 'enough postings?' decision."""
    t = set(_norm(title).split())
    for v in variants:
        toks = [w for w in _norm(v).split() if w not in _STOP]
        if toks and sum(w in t for w in toks) / len(toks) >= 0.5:
            return True
    return False


# ------------------------------------------------------------------ salary
_MULT = {"hour": 2080, "day": 230, "week": 52, "month": 12, "year": 1}
# (hourly ceiling, daily ceiling, annual floor) in local currency.
_PERIOD_HINTS = {
    "USD": (200, 1500, 15000), "GBP": (150, 1200, 12000), "EUR": (150, 1200, 12000),
    "INR": (1000, 1000, 120000), "AUD": (250, 1800, 20000), "CAD": (250, 1800, 20000),
}


def to_usd(amount: float, ccy: str) -> Optional[float]:
    r = settings.fx_to_usd.get((ccy or "").upper())
    return amount * r if r else None


def convert(amount: float, from_ccy: str, to_ccy: str) -> Optional[float]:
    if from_ccy.upper() == to_ccy.upper():
        return amount
    usd = to_usd(amount, from_ccy)
    r = settings.fx_to_usd.get(to_ccy.upper())
    return usd / r if (usd is not None and r) else None


def infer_period(value: float, ccy: str) -> str:
    """Guess pay period from magnitude when the source doesn't state it."""
    hints = _PERIOD_HINTS.get(ccy.upper())
    if hints is None:  # unknown currency: judge on the USD-equivalent
        usd = to_usd(value, ccy) or value
        value, hints = usd, _PERIOD_HINTS["USD"]
    hour_c, day_c, year_f = hints
    if value < hour_c:
        return "hour"
    if value < day_c:
        return "day"
    if value < year_f:
        return "month"
    return "year"


def posting_salary(p: dict, extraction: Optional[dict], target_ccy: str) -> Optional[dict]:
    """Annual salary midpoint in target currency, or None if pay isn't disclosed.

    Priority: Adzuna's structured fields when they came from the ad (not predicted),
    then pay the LLM found stated in the description. Adzuna *predicted* salaries are
    ignored because they are model estimates, not employer disclosures.
    """
    local = ADZUNA_COUNTRIES.get(p.get("country", ""), target_ccy)
    lo = hi = None
    ccy, period, source = local, None, None
    if (p.get("salary_min") or p.get("salary_max")) and not p.get("salary_is_predicted"):
        lo, hi, source = p.get("salary_min"), p.get("salary_max"), "adzuna"
    elif extraction and (extraction.get("salary_min") or extraction.get("salary_max")):
        lo, hi = extraction.get("salary_min"), extraction.get("salary_max")
        ccy = (extraction.get("salary_currency") or local).upper()
        period, source = extraction.get("salary_period"), "text"
    if not (lo or hi):
        return None
    lo, hi = lo or hi, hi or lo
    if max(lo, hi) < 5:  # "1" or "0.5" is a placeholder, not pay
        return None
    if hi < lo:
        lo, hi = hi, lo
    mid = (lo + hi) / 2
    inferred = period is None
    period = period or infer_period(mid, ccy)
    annual = mid * _MULT[period]
    conv = convert(annual, ccy, target_ccy)
    if conv is None:
        return None
    # Sanity bounds on the USD-equivalent to drop garbage (e.g. "1" or 99,999,999).
    usd = to_usd(annual, ccy) or annual
    if usd < 1500 or usd > 2_000_000:
        return None
    return {"annual": conv, "period_raw": period, "period_inferred": inferred,
            "source": source, "currency_raw": ccy}


# ------------------------------------------------------------------ skills
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react js": "React", "react.js": "React",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "tableau": "Tableau", "sql": "SQL", "structured query language": "SQL", "t sql": "T-SQL", "tsql": "T-SQL",
    "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "python": "Python", "python3": "Python", "python 3": "Python", "r": "R", "r programming": "R",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "google cloud platform": "GCP", "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI", "genai": "Generative AI", "gen ai": "Generative AI",
    "generative ai": "Generative AI", "llm": "LLMs", "llms": "LLMs",
    "nlp": "NLP", "natural language processing": "NLP",
    "ci cd": "CI/CD", "cicd": "CI/CD", "ci/cd": "CI/CD",
    "golang": "Go", "go": "Go", "c#": "C#", "csharp": "C#", "c sharp": "C#", "c++": "C++", "cpp": "C++",
    ".net": ".NET", "dotnet": ".NET", "net core": ".NET", "asp.net": "ASP.NET",
    "autocad": "AutoCAD", "auto cad": "AutoCAD", "solidworks": "SolidWorks", "solid works": "SolidWorks",
    "pandas": "pandas", "numpy": "NumPy", "scikit learn": "scikit-learn", "sklearn": "scikit-learn",
    "spark": "Apache Spark", "apache spark": "Apache Spark", "pyspark": "PySpark",
    "airflow": "Apache Airflow", "apache airflow": "Apache Airflow", "dbt": "dbt",
    "snowflake": "Snowflake", "bigquery": "BigQuery", "big query": "BigQuery",
    "looker": "Looker", "looker studio": "Looker Studio", "google data studio": "Looker Studio",
    "statistics": "Statistics", "statistical analysis": "Statistics",
    "data visualisation": "Data Visualization", "data visualization": "Data Visualization",
    "communication": "Communication", "communication skills": "Communication",
    "stakeholder management": "Stakeholder Management", "git": "Git", "github": "GitHub",
    "java": "Java", "spring boot": "Spring Boot", "springboot": "Spring Boot",
    "rest": "REST APIs", "rest api": "REST APIs", "rest apis": "REST APIs", "restful apis": "REST APIs",
    "agile": "Agile", "scrum": "Scrum", "jira": "Jira", "linux": "Linux",
}


def canonical_skill(raw: str) -> Optional[str]:
    s = raw.strip().strip(".,;:()").lower()
    s = re.sub(r"\s+", " ", s)
    if not s or len(s) > 40:
        return None
    if s in SKILL_ALIASES:
        return SKILL_ALIASES[s]
    s2 = re.sub(r"[-_/]", " ", s)
    s2 = re.sub(r"\s+(skills?|programming|language)$", "", s2).strip()
    if s2 in SKILL_ALIASES:
        return SKILL_ALIASES[s2]
    s3 = s2.replace(" ", "")
    for k, v in SKILL_ALIASES.items():
        if k.replace(" ", "") == s3:
            return v
    # Unknown skill: title-case words, keep short all-caps acronyms.
    return " ".join(w.upper() if len(w) <= 3 and w.isalpha() else w.capitalize() for w in s2.split())


# ------------------------------------------------------------------ confidence
def confidence(n: int, consistent: bool = True) -> str:
    """High: >=30 postings and consistent. Medium: 10-29, or >=30 but mixed.
    Low: <10, or 10-29 and mixed."""
    level = 2 if n >= 30 else 1 if n >= 10 else 0
    if not consistent:
        level = max(0, level - 1)
    return ["Low", "Medium", "High"][level]


# ------------------------------------------------------------------ aggregate
_REMOTE = re.compile(r"\b(remote|work from home|wfh|fully remote)\b", re.I)
_HYBRID = re.compile(r"\bhybrid\b", re.I)


def _age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now - dt).total_seconds() / 86400)
    except ValueError:
        return None


def _pct(n: int, d: int) -> float:
    return round(100 * n / d, 1) if d else 0.0


def aggregate(postings: list[dict], extractions: dict[str, dict], target_ccy: str,
              now: Optional[datetime] = None) -> dict:
    """Compute every number the brief is allowed to cite."""
    now = now or datetime.now(timezone.utc)
    relevant = [p for p in postings if extractions.get(p["id"], {}).get("relevant", True)]
    n_rel = len(relevant)
    stats: dict = {"n_analysed": len(postings), "n_relevant": n_rel,
                   "n_not_relevant": len(postings) - n_rel, "currency": target_ccy}

    # Demand & volume ---------------------------------------------------
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    stats["recency"] = {
        "n": len(ages),
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "pct_last_7d": _pct(sum(a <= 7 for a in ages), len(ages)),
        "pct_last_30d": _pct(sum(a <= 30 for a in ages), len(ages)),
    }
    companies = Counter(p["company"] for p in relevant if p.get("company") and p["company"] != "Unknown")
    n_co = sum(companies.values())
    top = companies.most_common(10)
    stats["employers"] = {
        "n": n_co, "distinct": len(companies),
        "top": [{"name": c, "postings": k} for c, k in top],
        "top5_share_pct": _pct(sum(k for _, k in top[:5]), n_co),
    }

    # Compensation ------------------------------------------------------
    sal = []
    for p in relevant:
        s = posting_salary(p, extractions.get(p["id"]), target_ccy)
        if s:
            sal.append((p["id"], s))
    vals = sorted(s["annual"] for _, s in sal)
    predicted = sum(1 for p in relevant if p.get("salary_is_predicted"))
    sal_stats = {"n": len(vals), "currency": target_ccy, "period": "year",
                 "pct_disclosed": _pct(len(vals), n_rel),
                 "n_adzuna_predicted_excluded": predicted,
                 "n_period_inferred": sum(1 for _, s in sal if s["period_inferred"] and s["period_raw"] != "year"),
                 "n_non_annual": sum(1 for _, s in sal if s["period_raw"] != "year"),
                 "n_converted_currency": sum(1 for _, s in sal if s["currency_raw"] != target_ccy),
                 "posting_ids": [pid for pid, _ in sal]}
    if len(vals) >= 4:
        q1, med, q3 = statistics.quantiles(vals, n=4, method="inclusive")
        sal_stats.update(p25=round(q1), median=round(med), p75=round(q3),
                         min=round(vals[0]), max=round(vals[-1]))
        sal_stats["spread_ratio"] = round((q3 - q1) / med, 2) if med else None
    elif vals:
        sal_stats.update(median=round(statistics.median(vals)), min=round(vals[0]), max=round(vals[-1]))
    stats["salary"] = sal_stats

    # Skills (once per posting, variants merged) --------------------------
    skill_counts: Counter = Counter()
    n_with_skills = 0
    for p in relevant:
        raw = extractions.get(p["id"], {}).get("skills") or []
        canon = {c for c in (canonical_skill(s) for s in raw) if c}
        if canon:
            n_with_skills += 1
            skill_counts.update(canon)
    stats["skills"] = {
        "n": n_with_skills,
        "top": [{"skill": s, "postings": k, "pct": _pct(k, n_with_skills)}
                for s, k in skill_counts.most_common(15)],
        "distinct": len(skill_counts),
    }

    # Seniority / work mode / contract ----------------------------------
    sen = Counter(extractions.get(p["id"], {}).get("seniority") or "unknown" for p in relevant)
    known = sum(v for k, v in sen.items() if k != "unknown")
    stats["seniority"] = {"n": known, "breakdown": dict(sen.most_common())}
    remote = sum(bool(_REMOTE.search(f"{p['title']} {p['description']}")) for p in relevant)
    hybrid = sum(bool(_HYBRID.search(f"{p['title']} {p['description']}")) for p in relevant)
    stats["work_mode"] = {"n": n_rel, "pct_remote_mentioned": _pct(remote, n_rel),
                          "pct_hybrid_mentioned": _pct(hybrid, n_rel)}
    ct = Counter(p.get("contract_type") for p in relevant if p.get("contract_type"))
    tm = Counter(p.get("contract_time") for p in relevant if p.get("contract_time"))
    stats["contract_type"] = {"n": sum(ct.values()) or sum(tm.values()),
                              "contract_type": dict(ct), "contract_time": dict(tm)}
    stats["volume"] = {"n": n_rel, "relevant_postings": n_rel}
    stats["pay_disclosure"] = {"n": n_rel, "pct_disclosed": sal_stats["pct_disclosed"]}
    return stats


def evidence_for(stat_ref: str, stats: dict) -> tuple[int, str, str]:
    """(n_postings, confidence, basis) for an insight that cites stats[stat_ref]."""
    block = stats.get(stat_ref, {}) or {}
    n = int(block.get("n", 0) or 0)
    consistent, why = True, ""
    if stat_ref == "salary":
        spread = block.get("spread_ratio")
        mixed = block.get("n_non_annual", 0) > 0.5 * max(n, 1)
        if (spread is not None and spread > 0.6) or mixed:
            consistent = False
            why = "; wide spread or mostly non-annual pay converted, downgraded one level"
        if block.get("n_converted_currency"):
            why += "; includes FX-converted figures (static rates)"
    if stat_ref == "skills" and block.get("top") and block["top"][0]["pct"] < 15:
        consistent, why = False, "; no skill appears in >15% of postings, downgraded one level"
    conf = confidence(n, consistent)
    basis = f"{n} postings in '{stat_ref}' data{why}"
    return n, conf, basis
