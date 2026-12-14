"""The structured-output repair loop: bad output -> error fed back -> retry -> fallback."""
from scout.llm import LLMGateway
from scout.schemas import SearchPlan

GOOD = {"title_variants": ["Data Analyst"], "country": "in", "where": "Bangalore"}


class Stub:
    def __init__(self, outputs):
        self.outputs, self.seen = list(outputs), []

    def with_structured_output(self, schema, **kw):
        return self

    def invoke(self, msgs):
        self.seen.append(msgs)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def gateway(primary, fallback=None):
    g = LLMGateway.__new__(LLMGateway)
    g.primary, g.fallback = primary, fallback
    return g


def test_repairs_invalid_output_with_feedback():
    p = Stub([{"title_variants": [], "country": "xx", "where": ""}, GOOD])
    out = gateway(p).structured(SearchPlan, [])
    assert out.where == "Bangalore"
    assert "invalid" in p.seen[1][-1].content          # validation error was fed back


def test_falls_back_to_second_model():
    p = Stub([None, None, None])
    f = Stub([GOOD])
    assert gateway(p, f).structured(SearchPlan, []).country == "in"
