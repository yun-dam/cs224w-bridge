"""BuildingQA evaluation driver.

  run    answer every question with the BKGQA agent for one context configuration (E0 no context, E1, E5, E9),
         one subprocess per question (evaluation.run_one_question) with a wall-clock limit; records go to
         runs/e2e_bkgqa/<config><tag>/<run>/records, collected in results.jsonl;
  score  row / entity / exact / arity F1 of every record against the gold rows (BuildingQA metrics), per run
         and averaged over runs -> runs/e2e_bkgqa/scores.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common.rdf import ROOT
from evaluation import qsets

BQ = ROOT / "data" / "BuildingQA"
MODEL_PRICES = {"gemini-2.5-flash": (0.30 / 1e6, 2.50 / 1e6),
                "gemini-4-hydrogen": (1.50 / 1e6, 7.50 / 1e6),
                "nemotron-super-3": (0.15 / 1e6, 0.65 / 1e6)}


def record_usd(r):
    pin, pout = MODEL_PRICES.get(r.get("llm_model"), (0.0, 0.0))
    return r.get("tokens_in", 0) * pin + r.get("tokens_out", 0) * pout


QUESTION_TIMEOUT = 1500
sys.path.insert(0, str(BQ))

CFG = {"tag": "", "store": "Oxigraph", "refiner": False, "ctx_dir": None, "out_root": None}


def root():
    if CFG.get("out_root"):
        return Path(CFG["out_root"])
    return qsets.OUT_ROOT


def ctx_dir():
    return Path(CFG["ctx_dir"]) if CFG.get("ctx_dir") else qsets.CONTEXT_DIR


def questions():
    return list(qsets.questions())


safe = qsets.safe


def run_one(config, run, qkey, force):
    rec = root() / f"{config}{CFG['tag']}" / str(run) / "records" / f"{safe(qkey)}.json"
    if rec.exists() and not force:
        return qkey, "skip", 0
    env = dict(os.environ, GOOGLE_CLOUD_LOCATION=os.environ.get("BKGQA_LOCATION", "us-central1"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-m", "evaluation.run_one_question", "--config", config, "--run", str(run), "--qkey", qkey,
           "--tag", CFG["tag"], "--store", CFG["store"]]
    if CFG["refiner"]:
        cmd.append("--refiner")
    if CFG.get("ctx_dir"):
        cmd += ["--ctx-dir", str(CFG["ctx_dir"])]
    if CFG.get("out_root"):
        cmd += ["--out-root", str(CFG["out_root"])]
    if force:
        cmd.append("--force")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=QUESTION_TIMEOUT)
    except subprocess.TimeoutExpired:
        write_timeout_record(config, run, qkey, time.time() - t0)
        return qkey, f"fail: wall-clock timeout {QUESTION_TIMEOUT}s (killed, scored 0)", time.time() - t0
    status = "ok" if p.returncode == 0 and rec.exists() else f"fail rc={p.returncode} {p.stderr[-300:]}"
    return qkey, status, time.time() - t0


def write_timeout_record(config, run, qkey, dt):
    rdir = root() / f"{config}{CFG['tag']}" / str(run)
    log = rdir / "logs" / f"{safe(qkey)}.jsonl"
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    start = next((l for l in lines if l.get("event") == "start"), {})
    q = next(x for x in questions() if x["qkey"] == qkey)
    rec = {"qkey": safe(qkey), "qid": qkey, "config": config, "run": str(run), "building": q["building"],
           "group": q["group"], "agent": "bkgqa", "dataset": "buildingqa",
           "question": q["text"], "source": q["source"], "pid": start.get("pid"), "agent_start": start.get("agent_start"),
           "context_tokens": 0, "final_sparql": None, "rows_agent": [], "rows_eval": None,
           "reexec_error": "no sparql", "error": f"wall-clock timeout {QUESTION_TIMEOUT}s; process killed",
           "latency_s": round(dt, 1), "n_tool_calls": sum(1 for l in lines if "response" in l),
           "tokens_in": sum(l.get("tokens_in", 0) for l in lines), "tokens_out": sum(l.get("tokens_out", 0) for l in lines),
           "llm_calls": sum(1 for l in lines if "response" in l), "llm_retries": 0,
           "llm_provider": os.environ.get("BKGQA_PROVIDER", "vertex"),
           "llm_model": (os.environ.get("LLM_MODEL", "") if os.environ.get("BKGQA_PROVIDER") == "openai"
                         else os.environ.get("BKGQA_MODEL", "gemini-2.5-flash"))}
    if config in ("E1", "E5", "E9"):
        rec["context_tokens"] = json.loads((ctx_dir() / f"contexts_{config}.json").read_text(encoding="utf-8"))[qkey]["tokens"]
    (rdir / "records").mkdir(parents=True, exist_ok=True)
    (rdir / "records" / f"{safe(qkey)}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")


_COST_CACHE = {}


def cost_so_far():
    scope = {m.strip() for m in os.environ.get("EVAL_COST_MODELS", "").split(",") if m.strip()}
    tin = tout = usd = 0
    for f in root().glob("*/*/records/*.json"):
        mt = f.stat().st_mtime
        c = _COST_CACHE.get(f)
        if c is None or c[0] != mt:
            r = json.loads(f.read_text(encoding="utf-8"))
            c = _COST_CACHE[f] = (mt, r.get("tokens_in", 0), r.get("tokens_out", 0), record_usd(r), r.get("llm_model"))
        if scope and c[4] not in scope:
            continue
        tin += c[1]
        tout += c[2]
        usd += c[3]
    return tin, tout, usd


def cmd_run(a):
    qs = questions()
    if getattr(a, "qkeys", None):
        qs = [q for q in qs if q["qkey"] in a.qkeys]
    if getattr(a, "buildings", None):
        qs = [q for q in qs if q["building"] in a.buildings]
    if a.limit:
        qs = qs[: a.limit]
    print(f"{a.config} run {a.run}: {len(qs)} questions, {a.workers} workers", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        redo = set()
        if a.rerun_errors:
            for q in qs:
                p = root() / f"{a.config}{CFG['tag']}" / str(a.run) / "records" / f"{safe(q['qkey'])}.json"
                if p.exists() and a.rerun_errors in (json.loads(p.read_text(encoding="utf-8")).get("error") or ""):
                    redo.add(q["qkey"])
            print(f"re-running {len(redo)} records whose error contains {a.rerun_errors!r}: {sorted(redo)}", flush=True)
            qs = [q for q in qs if q["qkey"] in redo]
        futs = [ex.submit(run_one, a.config, a.run, q["qkey"], a.force or q["qkey"] in redo) for q in qs]
        for f in futs:
            qkey, status, dt = f.result()
            done += 1
            if status != "skip":
                tin, tout, usd = cost_so_far()
                print(f"[{done}/{len(qs)}] {qkey} {status[:200]} {dt:.0f}s | total ${usd:.2f}", flush=True)
                if usd > a.max_usd:
                    print("COST CAP REACHED; stopping", flush=True)
                    ex.shutdown(cancel_futures=True)
                    break
    rdir = root() / f"{a.config}{CFG['tag']}" / str(a.run)
    with open(rdir / "results.jsonl", "w", encoding="utf-8") as f:
        for q in questions():
            p = rdir / "records" / f"{safe(q['qkey'])}.json"
            if p.exists():
                f.write(p.read_text(encoding="utf-8").strip() + "\n")


def score_record(r, gold_rows):
    import metrics as M
    pred = r.get("rows_eval")
    if pred is None:
        pred = r.get("rows_agent") or []
    if not pred:
        return {"arity_f1": 0.0, "entity_f1": 0.0, "row_f1": 0.0, "exact_f1": 0.0}
    em = M.get_entity_and_row_matching_f1(gold_rows, pred)
    return {"arity_f1": float(M.get_arity_matching_f1(pred, gold_rows)), "entity_f1": float(em["entity_set_f1"]),
            "row_f1": float(em["row_matching_f1"]), "exact_f1": float(M.get_exact_match_f1(gold_rows, pred))}


def _score_job(t):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return score_record(t[1], t[2])


def cmd_score(a):
    gold = qsets.gold()
    qs = {q["qkey"]: q for q in questions()}
    E2E = root()
    per = {}
    cache_f = E2E / "score_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    pending = []
    for res in sorted(E2E.glob("*/*/results.jsonl")):
        cfg, run = res.parent.parent.name, res.parent.name
        if run == "test":
            continue
        for line in res.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = f"{cfg}/{run}/{r['qid']}/{r.get('agent_start')}"
            if key not in cache:
                pending.append((key, r, gold[r["qid"].split("#")[0]]))
    if pending:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(8) as ex:
            for i, (key, sc) in enumerate(zip([t[0] for t in pending], ex.map(_score_job, pending, chunksize=2))):
                cache[key] = sc
                if i % 50 == 0:
                    cache_f.write_text(json.dumps(cache))
        cache_f.write_text(json.dumps(cache))
    for res in sorted(E2E.glob("*/*/results.jsonl")):
        cfg, run = res.parent.parent.name, res.parent.name
        if run == "test":
            continue
        d = {}
        for line in res.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = f"{cfg}/{run}/{r['qid']}/{r.get('agent_start')}"
            if key not in cache:
                cache[key] = _score_job((key, r, gold[r["qid"].split("#")[0]]))
            s = dict(cache[key])
            s.update({"tokens_in": r.get("tokens_in", 0), "tokens_out": r.get("tokens_out", 0),
                      "latency_s": r.get("latency_s"), "tool_calls": r.get("n_tool_calls"),
                      "error": r.get("error"), "context_tokens": r.get("context_tokens", 0),
                      "usd": record_usd(r)})
            d[r["qid"]] = s
        per[(cfg, run)] = d
    cache_f.write_text(json.dumps(cache))
    metrics = ["row_f1", "entity_f1", "exact_f1", "arity_f1"]
    blds = sorted({q["group"] for q in qs.values()})
    out = {"configs": {}}
    for cfg in sorted({c for c, _ in per}):
        runs = sorted(r for c, r in per if c == cfg)
        rs = []
        for run in runs:
            d = per[(cfg, run)]
            row = {"n": len(d)}
            for m in metrics:
                row[f"qw_{m}"] = float(np.mean([d[k][m] for k in d])) if d else 0
                pb = [np.mean([d[k][m] for k in d if qs[k]["group"] == b]) for b in blds
                      if any(qs[k]["group"] == b for k in d)]
                row[f"macro_{m}"] = float(np.mean(pb)) if pb else 0
                for b in blds:
                    v = [d[k][m] for k in d if qs[k]["group"] == b]
                    row[f"{b}_{m}"] = float(np.mean(v)) if v else None
                for src in sorted({q["source"] for q in qs.values()}):
                    v = [d[k][m] for k in d if qs[k]["source"] == src]
                    row[f"src_{src}_{m}"] = float(np.mean(v)) if v else None
            tin = sum(d[k]["tokens_in"] for k in d)
            tout = sum(d[k]["tokens_out"] for k in d)
            row.update({"tokens_in": tin, "tokens_out": tout, "usd": sum(d[k]["usd"] for k in d),
                        "mean_latency_s": float(np.mean([d[k]["latency_s"] or 0 for k in d])),
                        "mean_tool_calls": float(np.mean([d[k]["tool_calls"] or 0 for k in d])),
                        "mean_context_tokens": float(np.mean([d[k]["context_tokens"] or 0 for k in d])),
                        "n_errors": sum(1 for k in d if d[k]["error"])})
            rs.append(row)
        agg = {}
        for key in rs[0]:
            vals = [r[key] for r in rs if r.get(key) is not None]
            if vals and isinstance(vals[0], (int, float)):
                agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)) if len(vals) > 1 else 0.0}
        out["configs"][cfg] = {"runs": runs, "per_run": rs, "agg": agg}
    out["per_question"] = {f"{c}/{r}": d for (c, r), d in per.items()}
    (E2E / "scores.json").write_text(json.dumps(out, indent=1))
    for cfg, v in out["configs"].items():
        ag = v["agg"]
        print(cfg, v["runs"], "Row qw %.3f±%.3f macro %.3f | Ent %.3f Exact %.3f Arity %.3f | $%.2f" % (
            ag["qw_row_f1"]["mean"], ag["qw_row_f1"]["std"], ag["macro_row_f1"]["mean"],
            ag["qw_entity_f1"]["mean"], ag["qw_exact_f1"]["mean"], ag["qw_arity_f1"]["mean"], ag["usd"]["mean"]))
        print("   per bldg row:", {b: round(ag[f"{b}_row_f1"]["mean"], 3) for b in blds if f"{b}_row_f1" in ag})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="")
    ap.add_argument("--store", default="Oxigraph", choices=["default", "Oxigraph"])
    ap.add_argument("--refiner", action="store_true")
    ap.add_argument("--ctx-dir", default=None)
    ap.add_argument("--out-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True, choices=["E0", "E1", "E5", "E9"]); r.add_argument("--run", required=True)
    r.add_argument("--workers", type=int, default=4); r.add_argument("--force", action="store_true")
    r.add_argument("--limit", type=int); r.add_argument("--buildings", nargs="*"); r.add_argument("--qkeys", nargs="*")
    r.add_argument("--rerun-errors", default=None); r.add_argument("--max-usd", type=float, default=1000.0)
    sub.add_parser("score")
    a = ap.parse_args()
    absol = lambda x: (str(Path(x) if Path(x).is_absolute() else ROOT / x) if x else None)
    CFG.update(tag=a.tag, store=a.store, refiner=a.refiner,
               ctx_dir=absol(a.ctx_dir), out_root=absol(a.out_root))
    {"run": cmd_run, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
