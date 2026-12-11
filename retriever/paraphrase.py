"""Question texts of synthetic queries: template question plus a technical and a plain paraphrase.

Paraphrases are read from retriever/data/paraphrases.jsonl.gz (keyed by building, query set and query
signature). With llm=True, queries missing there are paraphrased by Gemini 2.5 Flash on Vertex AI
(GOOGLE_CLOUD_PROJECT, application-default credentials), 8 queries per request, and the new paraphrases are
appended to runs/paraphrases_new.jsonl.
"""
import gzip
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from retriever import paths

MODEL = "gemini-2.5-flash"
PROMPT = """You write natural-language questions that building engineers or facility managers would ask about a building knowledge graph (Brick Schema / ASHRAE 223P).
For each item below you get a template question and the SPARQL query it describes. Write TWO paraphrases per item:
- "technical": precise building-automation / HVAC wording (may use domain terms such as sensor, VAV box, zone, timeseries id, unit, external reference); do not use SPARQL, variable names, prefixes like "s223:" or camelCase identifiers.
- "plain": everyday wording a facility manager would type; no ontology jargon.
Both paraphrases must be a single question or request that asks for ALL the same returned columns (each listed item) and keeps the same constraints/relationships. Do not invent filters or specific entity names.
Return ONLY a JSON list: [{{"id": <id>, "technical": "...", "plain": "..."}}, ...]

Items:
{items}"""


def load():
    out = {}
    for f in (paths.PARAPHRASES, paths.RUNS / "paraphrases_new.jsonl"):
        if not f.exists():
            continue
        opener = gzip.open if f.suffix == ".gz" else open
        with opener(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    out[(d["building"], d["set"], d["signature"])] = d
    return out


def _parse_json_list(txt):
    try:
        v = json.loads(txt)
    except Exception:
        m = re.search(r"\[.*\]", txt or "", re.S)
        if not m:
            return []
        try:
            v = json.loads(m.group(0))
        except Exception:
            return []
    return v if isinstance(v, list) else []


def _call(model, prompt, max_tries=7):
    delay = 5.0
    for _ in range(max_tries):
        try:
            r = model.generate_content(prompt, generation_config={"temperature": 0.7,
                                                                  "response_mime_type": "application/json"})
            return r.text
        except Exception as e:
            if "429" in str(e) or "Resource exhausted" in str(e) or "503" in str(e) or "500" in str(e):
                time.sleep(delay)
                delay = min(delay * 2, 160)
            else:
                print("paraphrase request failed:", type(e).__name__, str(e)[:200], flush=True)
                time.sleep(2)
    return ""


def llm_paraphrases(items, workers=4, batch=8):
    """items: [(key, template, sparql)] -> {key: {"technical": ..., "plain": ...}}."""
    import vertexai
    from vertexai.generative_models import GenerativeModel
    vertexai.init(project=os.environ["GOOGLE_CLOUD_PROJECT"],
                  location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"))
    model = GenerativeModel(MODEL)
    chunks = [items[i:i + batch] for i in range(0, len(items), batch)]

    def run(chunk):
        parts = []
        for k, (_, t, s) in enumerate(chunk):
            s_body = re.sub(r"PREFIX[^\n]*\n", "", s).strip()
            parts.append(f"id: {k}\ntemplate: {t}\nsparql:\n{s_body}")
        got = {}
        for d in _parse_json_list(_call(model, PROMPT.format(items="\n\n".join(parts)))):
            try:
                k = int(d["id"])
                if 0 <= k < len(chunk) and d.get("technical") and d.get("plain"):
                    got[chunk[k][0]] = {"technical": str(d["technical"]).strip(), "plain": str(d["plain"]).strip()}
            except Exception:
                continue
        return got

    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(run, ch) for ch in chunks]):
            out.update(f.result())
    return out


def add_questions(results, set_name, llm=False):
    """Set "questions" = [template, technical, plain] (template only if no paraphrase) on every query."""
    para = load()
    if llm:
        items = [((r["building"], set_name, q["signature"]), q["template"], q["sparql_query"])
                 for r in results for q in r["queries"] if (r["building"], set_name, q["signature"]) not in para]
        if items:
            new = llm_paraphrases(items)
            with open(paths.RUNS / "paraphrases_new.jsonl", "a", encoding="utf-8") as f:
                for (b, s, sig), d in new.items():
                    rec = {"building": b, "set": s, "signature": sig, **d}
                    para[(b, s, sig)] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = missing = 0
    for r in results:
        for q in r["queries"]:
            p = para.get((r["building"], set_name, q["signature"]))
            q["questions"] = [q["template"]] + ([p["technical"], p["plain"]] if p else [])
            n += 1
            missing += p is None
    if missing:
        print(f"{missing}/{n} {set_name} queries have no paraphrase (template question only)", flush=True)
