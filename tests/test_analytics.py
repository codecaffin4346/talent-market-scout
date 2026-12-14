from scout.analytics import canonical_skill, confidence, dedupe, infer_period, posting_salary, title_matches


def test_skill_variants_merge():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL") == "PostgreSQL"
    assert canonical_skill("MS Excel") == canonical_skill("excel") == "Excel"
    assert canonical_skill("Power-BI") == "Power BI"
    assert canonical_skill("node js") == "Node.js"
    assert canonical_skill("  ") is None


def test_period_inference():
    assert infer_period(25, "USD") == "hour"
    assert infer_period(450, "GBP") == "day"
    assert infer_period(4000, "USD") == "month"
    assert infer_period(85000, "USD") == "year"
    assert infer_period(1_200_000, "INR") == "year"


def _p(**kw):
    base = {"id": "x", "country": "gb", "salary_min": None, "salary_max": None, "salary_is_predicted": False}
    base.update(kw)
    return base


def test_salary_rules():
    hourly = posting_salary(_p(salary_min=20, salary_max=30), None, "GBP")
    assert hourly["annual"] == 25 * 2080 and hourly["period_raw"] == "hour"
    assert posting_salary(_p(salary_min=50000, salary_max=50000, salary_is_predicted=True), None, "GBP") is None
    text = posting_salary(_p(), {"salary_min": 1200000, "salary_max": 1800000, "salary_currency": "INR",
                                 "salary_period": "year"}, "USD")
    assert 17000 < text["annual"] < 19000
    assert posting_salary(_p(salary_min=1, salary_max=1), None, "GBP") is None   # garbage dropped


def test_confidence_thresholds():
    assert confidence(45) == "High"
    assert confidence(45, consistent=False) == "Medium"
    assert confidence(12) == "Medium"
    assert confidence(5) == "Low"


def test_dedupe_catches_reposts():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Leeds"}
    b = {"id": "2", "title": "Data  Analyst", "company": "ACME", "location": "Leeds"}
    kept, removed = dedupe([a, b, a])
    assert len(kept) == 1 and removed == 2


def test_title_match():
    assert title_matches("Senior Data Analyst - Finance", ["Data Analyst"])
    assert not title_matches("Warehouse Operative", ["Data Analyst"])
