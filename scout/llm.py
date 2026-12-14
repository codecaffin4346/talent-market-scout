"""One place that talks to the model.

* structured(): Pydantic structured output with repair-retries (the validation error
  is fed back to the model) and an optional fallback model.
* tool_model(): the chat model with the jobs tool bound, for the fetch loop.

Tests swap the whole gateway with set_llm(FakeLLM()).
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional, Sequence, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from .config import settings
from .tools import TOOLS

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMGateway:
    def __init__(self, model: str, fallback: str = ""):
        from langchain.chat_models import init_chat_model

        self.primary = init_chat_model(model, temperature=0)
        self.fallback = init_chat_model(fallback, temperature=0) if fallback else None
        self.model_name = model

    def structured(self, schema: type[T], messages: Sequence[BaseMessage], attempts: int = 3) -> T:
        last_err: Optional[Exception] = None
        for model in filter(None, [self.primary, self.fallback]):
            runnable = model.with_structured_output(schema, method="function_calling")
            msgs = list(messages)
            for i in range(attempts):
                try:
                    out = runnable.invoke(msgs)
                    if out is None:
                        raise ValueError("model returned no structured output")
                    if isinstance(out, dict):
                        out = schema.model_validate(out)
                    return out
                except Exception as e:  # malformed JSON, validation error, API hiccup
                    last_err = e
                    log.warning("structured output %s failed (try %d): %s", schema.__name__, i + 1, e)
                    msgs = list(messages) + [HumanMessage(
                        f"Your previous answer was invalid: {str(e)[:500]}\n"
                        f"Return ONLY a valid {schema.__name__} object.")]
            log.warning("switching to fallback model for %s", schema.__name__)
        raise RuntimeError(f"Structured output for {schema.__name__} failed: {last_err}")

    def tool_model(self):
        return self.primary.bind_tools(TOOLS)


_override = None


def set_llm(llm) -> None:
    """Inject a fake gateway (tests) or a custom one."""
    global _override
    _override = llm
    _default.cache_clear()


@lru_cache(maxsize=1)
def _default() -> LLMGateway:
    return LLMGateway(settings.llm_model, settings.llm_fallback_model)


def get_llm():
    return _override or _default()
