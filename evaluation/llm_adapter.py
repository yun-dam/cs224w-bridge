"""Adapters around the BKGQA agent: LLM call logging and token counting, retry on rate limits, capped sleeps,
and an OpenAI-compatible provider in place of Vertex AI (BKGQA_PROVIDER=openai)."""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CWD = ROOT / "runs" / "e2e" / "_cwd"
SLEEP_CAP = 2.0
_real_sleep = time.sleep


def prepare_cwd():
    CWD.mkdir(parents=True, exist_ok=True)
    os.chdir(CWD)


class CallLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")
        self.tokens_in = self.tokens_out = self.calls = self.retries = 0

    def write(self, rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()


PROVIDER = os.environ.get("BKGQA_PROVIDER", "vertex")
LLM_MODEL = os.environ.get("LLM_MODEL", "")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "16384"))
LLM_SEED = os.environ.get("LLM_SEED")
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT")


class _ChatResponse:

    def __init__(self, resp):
        from types import SimpleNamespace as NS
        msg = resp.choices[0].message
        self.text = msg.content or ""
        u = resp.usage
        self.usage_metadata = NS(prompt_token_count=u.prompt_tokens, candidates_token_count=u.completion_tokens,
                                 total_token_count=u.prompt_tokens + u.completion_tokens)
        self.candidates = [NS(content=NS(parts=[NS(text=self.text)]))]
        det = getattr(u, "completion_tokens_details", None)
        self.reasoning_tokens = getattr(det, "reasoning_tokens", None) or 0
        self.finish_reason = resp.choices[0].finish_reason


def _chat_generate(contents):
    from evaluation import openai_client
    kw = {"max_tokens": LLM_MAX_TOKENS}
    if LLM_SEED:
        kw["seed"] = int(LLM_SEED)
    if LLM_REASONING_EFFORT:
        kw["reasoning_effort"] = LLM_REASONING_EFFORT
    prompt = contents if isinstance(contents, str) else str(contents)
    return _ChatResponse(openai_client.chat([{"role": "user", "content": prompt}], model=LLM_MODEL, **kw))


MALFORMED_RETRIES = 3
PLAIN_TEXT_NUDGE = ("\n\nIMPORTANT: Do not call functions or tools. Reply in plain text only, using exactly the "
                    "'Thought: ...' / 'Action: ...' format described above.")


def _malformed(r):
    try:
        return r.candidates[0].finish_reason.name == "MALFORMED_FUNCTION_CALL"
    except Exception:
        return False


def install_patches(log: CallLog):
    time.sleep = lambda s: _real_sleep(min(float(s), SLEEP_CAP))
    from vertexai.generative_models import GenerativeModel
    orig = GenerativeModel.generate_content
    if getattr(orig, "_patched", False):
        orig = orig._orig

    def patched(self, contents, *a, **kw):
        if PROVIDER == "openai":
            t0 = time.time()
            try:
                r = _chat_generate(contents)
            except Exception as e:
                log.write({"ts": datetime.now().isoformat(), "model": LLM_MODEL, "llm_error": f"{type(e).__name__}: {e}"[:500],
                           "latency_s": round(time.time() - t0, 2)})
                raise
            pin, pout = r.usage_metadata.prompt_token_count, r.usage_metadata.candidates_token_count
            log.tokens_in += pin
            log.tokens_out += pout
            log.calls += 1
            log.write({"ts": datetime.now().isoformat(), "model": LLM_MODEL,
                       "prompt": contents if isinstance(contents, str) else str(contents),
                       "response": r.text, "tokens_in": pin, "tokens_out": pout, "reasoning_tokens": r.reasoning_tokens,
                       "finish_reason": r.finish_reason, "seed": LLM_SEED,
                       "latency_s": round(time.time() - t0, 2), "attempt": 0})
            return r
        delay = 5.0
        for attempt in range(7):
            try:
                t0 = time.time()
                r = orig(self, contents, *a, **kw)
                for k in range(MALFORMED_RETRIES):
                    if not _malformed(r):
                        break
                    um0 = getattr(r, "usage_metadata", None)
                    log.tokens_in += getattr(um0, "prompt_token_count", 0) or 0
                    log.tokens_out += max((getattr(um0, "total_token_count", 0) or 0) - (getattr(um0, "prompt_token_count", 0) or 0), 0)
                    log.retries += 1
                    log.write({"ts": datetime.now().isoformat(), "malformed_function_call_retry": k + 1})
                    c = contents if k == 0 or not isinstance(contents, str) else contents + PLAIN_TEXT_NUDGE
                    r = orig(self, c, *a, **kw)
                um = getattr(r, "usage_metadata", None)
                pin = getattr(um, "prompt_token_count", 0) or 0
                tot = getattr(um, "total_token_count", 0) or 0
                pout = max(tot - pin, getattr(um, "candidates_token_count", 0) or 0)
                log.tokens_in += pin
                log.tokens_out += pout
                log.calls += 1
                try:
                    text = r.text
                except Exception:
                    try:
                        parts = r.candidates[0].content.parts
                        calls = [f"[function_call] {p.function_call.name}({dict(p.function_call.args or {})})"
                                 for p in parts if getattr(p, "function_call", None) is not None and p.function_call.name]
                        text = "\n".join([p.text for p in parts if getattr(p, "text", "")] + calls)
                    except Exception:
                        text = ""
                log.write({"ts": datetime.now().isoformat(), "model": getattr(self, "_model_name", ""),
                           "prompt": contents if isinstance(contents, str) else str(contents),
                           "response": text, "tokens_in": pin, "tokens_out": pout,
                           "latency_s": round(time.time() - t0, 2), "attempt": attempt})
                return r
            except Exception as e:
                msg = str(e)
                if any(k in msg for k in ("429", "ResourceExhausted", "Resource exhausted", "503", "Unavailable")) and attempt < 6:
                    log.retries += 1
                    log.write({"ts": datetime.now().isoformat(), "retry_after_error": msg[:300], "sleep_s": delay})
                    _real_sleep(delay)
                    delay = min(delay * 2, 160)
                    continue
                raise

    patched._patched = True
    patched._orig = orig
    GenerativeModel.generate_content = patched


def make_bkgqa_agent(ttl_path, context_block=None, log_dir=None, store="default", projection_refiner=False):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from BKGQA.agent import KGAgent
    agent = KGAgent(model=os.environ.get("BKGQA_MODEL", "gemini-2.5-flash"), use_decomposer=True, use_temporal_handler=True, max_iterations=15,
                    pre_call_sleep=SLEEP_CAP, post_call_sleep=SLEEP_CAP, decomposer_sleep=SLEEP_CAP,
                    log_dir=str(log_dir) if log_dir else None, context_block=context_block,
                    projection_refiner=projection_refiner)
    agent.initialize_graph(ttl_file=str(ttl_path), store=store)
    return agent
