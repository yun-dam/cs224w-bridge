import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLMS = ["gemini-2.5-flash", "gemini-4-hydrogen", "gpt-oss-120b", "nemotron-super-3", "qwen-3.8-flash-next"]
CONFIGS = ["E0", "E1", "E5", "E9"]
BLD = [("TUC_building", "TUC", 30), ("dflexlibs_multizone", "DFLEX", 36), ("bldg11", "BLDG11", 76), ("b59", "B59", 46)]


def runs_of(scores, tag):
    out = {}
    for key, d in scores["per_question"].items():
        t, run = key.split("/")
        if t == tag:
            out[run] = d
    return out


def building_of(qid):
    return {"TUC": "TUC_building", "DFLEXLIBS": "dflexlibs_multizone", "MORTAR": "bldg11", "LBNL": "b59"}[qid.split("_")[0]]


def per_run_means(runs):
    rows = []
    for d in runs.values():
        m = {b: st.mean(v["row_f1"] for q, v in d.items() if building_of(q) == b) for b, _, _ in BLD}
        m["Brick-3"] = sum(m[b] * w for b, _, w in BLD[:3]) / 142
        m["All-4"] = sum(m[b] * w for b, _, w in BLD) / 188
        rows.append(m)
    return rows


def question_means(runs):
    acc = {}
    for d in runs.values():
        for q, v in d.items():
            acc.setdefault(q, []).append(v["row_f1"])
    return {q: st.mean(v) for q, v in acc.items()}


scores = json.loads((ROOT / "runs" / "e2e_bkgqa" / "scores.json").read_text())

# Row-F1 per LLM, configuration, run and building, in the format of results/rowf1_per_run.csv
csv = ["llm,config,run," + ",".join(n for _, n, _ in BLD) + ",Brick-3,All-4"]
for llm in LLMS:
    for c in CONFIGS:
        for run, d in sorted(runs_of(scores, f"{c}_{llm}").items(), key=lambda kv: (len(kv[0]), kv[0])):
            m = per_run_means({run: d})[0]
            csv.append(f"{llm},{c},{run}," + ",".join(f"{m[b]:.4f}" for b, _, _ in BLD)
                       + f",{m['Brick-3']:.4f},{m['All-4']:.4f}")
(ROOT / "runs" / "rowf1_per_run.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
lines = ["| LLM | Config | runs | TUC | DFLEX | BLDG11 | B59 | Brick-3 | All-4 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
paired = ["| LLM | E9 vs E0 | E9 vs E1 | E9 vs E5 |", "|---|---|---|---|"]
for llm in LLMS:
    have = {c: runs_of(scores, f"{c}_{llm}") for c in CONFIGS}
    for c in CONFIGS:
        if not have[c]:
            continue
        rows = per_run_means(have[c])
        cells = [f"{st.mean(r[b] for r in rows):.3f}" for b, _, _ in BLD] + [f"{st.mean(r['Brick-3'] for r in rows):.3f}"]
        a4 = [r["All-4"] for r in rows]
        cells.append(f"{st.mean(a4):.3f} ± {st.stdev(a4):.3f}" if len(a4) > 1 else f"{a4[0]:.3f}")
        lines.append(f"| {llm} | {c} | {len(rows)} | " + " | ".join(cells) + " |")
    if have["E9"]:
        q9 = question_means(have["E9"])
        cells = []
        for c in ("E0", "E1", "E5"):
            if not have[c]:
                cells.append("-")
                continue
            qc = question_means(have[c])
            qs = [q for q in q9 if q in qc]
            w = sum(q9[q] - qc[q] > 0.05 for q in qs)
            l = sum(qc[q] - q9[q] > 0.05 for q in qs)
            cells.append(f"{st.mean(q9[q] for q in qs) - st.mean(qc[q] for q in qs):+.3f} ({w}/{l}/{len(qs) - w - l})")
        paired.append(f"| {llm} | " + " | ".join(cells) + " |")
text = "Row-F1, mean over runs\n\n" + "\n".join(lines) + "\n\nPaired gain of E9, All-4 (wins/losses/ties, ±0.05)\n\n" + "\n".join(paired) + "\n"
(ROOT / "runs" / "tables.md").write_text(text, encoding="utf-8")
print(text)
