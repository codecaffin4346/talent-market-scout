import httpx
import pytest

from scout import tools
from scout.tools import JobsAPIError, _get_with_retry, normalise_adzuna

RAW = {
    "id": "4321", "title": "Senior <strong>Data</strong> Analyst", "created": "2026-12-01T10:00:00Z",
    "company": {"display_name": "Acme &amp; Co"}, "location": {"display_name": "Bengaluru, Karnataka",
                                                               "area": ["India", "Karnataka"]},
    "description": "SQL &amp; Power BI…", "salary_min": 900000, "salary_max": 1400000,
    "salary_is_predicted": "1", "contract_time": "full_time", "redirect_url": "https://x",
}


def test_normalise_strips_html_and_flags_predicted_salary():
    p = normalise_adzuna(RAW, "in")
    assert p["id"] == "adzuna-in-4321"
    assert p["title"] == "Senior Data Analyst"
    assert p["company"] == "Acme & Co"
    assert p["salary_is_predicted"] is True


def _client(responses):
    seq = iter(responses)
    return httpx.Client(transport=httpx.MockTransport(lambda req: next(seq)))


def test_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    c = _client([httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(503),
                 httpx.Response(200, json={"count": 1, "results": [RAW]})])
    assert _get_with_retry(c, "https://api.test/x", {})["count"] == 1


def test_auth_error_fails_fast(monkeypatch):
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    with pytest.raises(JobsAPIError):
        _get_with_retry(_client([httpx.Response(401, text="bad key")]), "https://api.test/x", {})


def test_gives_up_after_repeated_timeouts(monkeypatch):
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)

    def boom(req):
        raise httpx.ReadTimeout("slow")
    c = httpx.Client(transport=httpx.MockTransport(boom))
    with pytest.raises(RuntimeError, match="unavailable"):
        _get_with_retry(c, "https://api.test/x", {})
