"""Mean ± s.d. over seeds of eval_baseline.py outputs; with the defaults it prints Table 3 of the blog.

Model names may carry a _s<k> suffix (seed k; seed 0 has none), stripped to group seeds. The pooled Brick
stratum is computed from the per-stratum results when a file lacks it (results/retriever_eval_s*.json), with
question-weighted means (path metrics weighted by the questions that have a candidate path).

python blog/code/experiments/aggregate_seeds.py            # results/retriever_eval_s{0,1,2}.json -> Table 3
python blog/code/experiments/aggregate_seeds.py runs/exp/retriever_eval_baselines*.json --strata brick s223
"""
import argparse
import collections
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRICK_STRATA = ("buildgraph", "mortar-brick", "brick-reference")
PATH_COLS = ("path_hit@1", "path_hit@5", "path_hit@10")
NAMES = {"v1_repro": "NBFNet-QC", "contextgnn": "NBFNet-QC", "mlp_text": "MLP", "gcn_norel_l6": "GCN (6 layers)",
         "compgcn_l2": "CompGCN (2 layers)", "compgcn_l6": "CompGCN (6 layers)",
         "compgcn_qc_l2": "CompGCN-QC (2 layers)", "compgcn_qc_l6": "CompGCN-QC (6 layers)"}
COLS = [("node_recall@10", "node R@10"), ("edge_recall@50", "edge R@50"), ("path_hit@1", "path Hit@1"),
        ("answer_f1", "answer F1")]


def pool(v, strata=BRICK_STRATA):
    parts = [v[s] for s in strata if s in v]
    out = {}
    for c in parts[0]:
        w = "n_path_questions" if c in PATH_COLS else "n_questions"
        num = [(p[c], p[w]) for p in parts if isinstance(p.get(c), (int, float)) and p[w]]
        if c.startswith("n_"):
            out[c] = sum(p[c] for p in parts)
        elif num:
            out[c] = sum(x * n for x, n in num) / sum(n for _, n in num)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", default=[str(HERE / "results" / f"retriever_eval_s{s}.json") for s in range(3)])
    ap.add_argument("--strata", nargs="*", default=["brick"])
    ap.add_argument("--out")
    a = ap.parse_args()
    vals = collections.defaultdict(lambda: collections.defaultdict(list))  # (model, stratum) -> col -> values
    params = {}
    for f in a.files:
        for name, v in json.load(open(f)).items():
            m = re.sub(r"_s\d+$", "", name)
            params[m] = v.get("params", 0)
            if "brick" not in v and any(s in v for s in BRICK_STRATA):
                v = v | {"brick": pool(v)}
            for st, r in v.items():
                if isinstance(r, dict):
                    for c, x in r.items():
                        if isinstance(x, (int, float)):
                            vals[(m, st)][c].append(float(x))
    summary = {}
    for (m, st), cols in vals.items():
        summary.setdefault(m, {"params": params[m]})[st] = {
            c: {"mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0, "n": len(xs)}
            for c, xs in cols.items()}
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)
    for st in a.strata:
        print(f"\n### {st}\n\n| model | params | seeds | " + " | ".join(h for _, h in COLS) + " |")
        print("|---|---:|---:|" + "---:|" * len(COLS))
        for m, v in summary.items():
            r = v.get(st)
            if r:
                cells = [f"{r[c]['mean']:.3f} ± {r[c]['std']:.3f}" if c in r else "–" for c, _ in COLS]
                print(f"| {NAMES.get(m, m)} | {v['params']:,} | {r['n_questions']['n']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
