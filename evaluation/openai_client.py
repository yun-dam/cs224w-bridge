"""OpenAI-compatible chat client (LLM_BASE_URL, LLM_API_KEY in the environment or .env), with retries and a
parallelism limit (LLM_MAX_PARALLEL)."""
import os
import threading
from pathlib import Path

import httpx
import openai
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, retry_if_exception_type, stop_after_attempt, wait_exponential

load_dotenv(Path(__file__).resolve().parents[1] / ".env", encoding="utf-8")

_SLOTS = threading.BoundedSemaphore(int(os.environ.get("LLM_MAX_PARALLEL", "3")))
_client = None


def client():
    global _client
    if _client is None:
        base = os.environ.get("LLM_BASE_URL", "").strip()
        key = os.environ.get("LLM_API_KEY", "").strip()
        if not base or not key:
            raise RuntimeError("set LLM_BASE_URL and LLM_API_KEY (environment or .env)")
        _client = openai.OpenAI(base_url=base, api_key=key, timeout=600, max_retries=0)
    return _client


_retry = retry(
    retry=(retry_if_exception_type((openai.RateLimitError, openai.InternalServerError,
                                    openai.APIConnectionError, openai.APITimeoutError,
                                    httpx.ConnectError, httpx.RemoteProtocolError))
           | retry_if_exception(lambda e: isinstance(e, openai.APIStatusError) and e.status_code == 408)),
    wait=wait_exponential(multiplier=2, min=10, max=300),
    stop=stop_after_attempt(8),
    reraise=True,
)


@_retry
def chat(messages, model, **kwargs):
    with _SLOTS:
        return client().chat.completions.create(model=model, messages=messages, **kwargs)
