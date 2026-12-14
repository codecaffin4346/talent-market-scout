"""Pydantic models.

Two families:
  * LLM-facing schemas (what we ask the model to return via structured output).
  * The final MarketBrief, assembled in code so every number traces back to postings.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# Adzuna's supported country endpoints and their local currency.
ADZUNA_COUNTRIES = {
    "gb": "GBP", "us": "USD", "in": "INR", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
    "br": "BRL", "mx": "MXN", "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR",
    "ch": "CHF",
}
CountryCode = Literal[
    "gb", "us", "in", "au", "ca", "de", "fr", "nl", "it", "es", "at", "be",
    "br", "mx", "nz", "pl", "sg", "za", "ch",
]

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
SalaryPeriod = Literal["hour", "day", "week", "month", "year"]


# ---------------------------------------------------------------- clarify step
class ClarityAssessment(BaseModel):
    """The model's judgement of whether the hiring request is specific enough to search."""

    is_clear: bool = Field(description="True only if role family AND searchable location are unambiguous.")
    reasons: list[str] = Field(default_factory=list, description="Why it is (un)clear, one short line each.")
    questions: list[str] = Field(
        default_factory=list, max_length=3,
        description="1-3 targeted questions if not clear. Each should offer concrete options.",
    )
    role: str = Field(description="Best current interpretation of the job title, e.g. 'Software Engineer'.")
    seniority: Optional[str] = Field(None, description="junior / mid / senior / lead, if known.")
    location_text: str = Field(description="City or region to search, '' for whole country.")
    country: Optional[CountryCode] = Field(None, description="Adzuna country code for the location.")
    work_mode: Optional[Literal["remote", "hybrid", "on-site"]] = None
    currency: Optional[str] = Field(None, description="ISO currency for the brief if the user stated one.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made to fill gaps.")


# ------------------------------------------------------------------ plan step
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5, description="2-5 common job-ad titles for this role.")
    broader_titles: list[str] = Field(default_factory=list, max_length=4,
                                      description="More general titles to use if the search is thin.")
    country: CountryCode
    where: str = Field(description="Location string for the jobs API ('' = whole country).")
    max_days_old: int = Field(30, ge=1, le=180)
    target_postings: int = Field(100, ge=10, le=1000)
    rationale: str = Field("", description="One line on why these titles/filters.")


# ------------------------------------------------------------ analysis step
class PostingExtraction(BaseModel):
    posting_id: str
    relevant: bool = Field(description="Does this posting match the target role (not just share a word)?")
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools explicitly requested.")
    seniority: Optional[Literal["intern", "junior", "mid", "senior", "lead", "unknown"]] = "unknown"
    salary_min: Optional[float] = Field(None, description="Only if pay is STATED in the text.")
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[SalaryPeriod] = None


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


# --------------------------------------------------------------- brief step
StatRef = Literal[
    "volume", "recency", "employers", "salary", "pay_disclosure", "skills",
    "seniority", "work_mode", "contract_type",
]


class InsightDraft(BaseModel):
    statement: str = Field(description="A specific finding that quotes numbers from the stats.")
    stat_ref: StatRef = Field(description="Which stats block this insight rests on.")


class BriefDraft(BaseModel):
    """What the LLM writes. Counts and confidence are attached afterwards in code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(min_length=3, max_length=8)
    suggested_title: str
    lead_skills: list[str] = Field(min_length=3, max_length=8, description="Pick from the top_skills list only.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line, citing the signals used.")


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    n_postings: int = Field(description="Number of postings behind this insight.")
    basis: str = Field(description="Which data the insight is based on and why this confidence.")


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: Optional[float] = Field(None, description="25th percentile")
    median: Optional[float] = None
    high: Optional[float] = Field(None, description="75th percentile")
    n_postings: int = 0
    note: str = ""


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    request: str
    questions_asked: list[str]
    answers_given: list[str]
    search_plan: dict
    search_attempts: int
    postings_fetched: int
    postings_analysed: int
    postings_relevant: int
    batches: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: dict = Field(description="The raw aggregates every number above comes from.")
