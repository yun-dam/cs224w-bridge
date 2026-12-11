"""Test-split retriever evaluation (33 held-out Build2SPARQL buildings) per stratum, plus the pooled Brick
stratum that Table 3 reports (BuildGraph + Mortar + Brick reference models, 27 buildings).

python blog/code/experiments/eval_baseline.py --models contextgnn compgcn_l2 compgcn_l6 gcn_norel_l6 mlp_text \
    compgcn_qc_l2 compgcn_qc_l6 [--knn --graphs runs/graphs/deepest]
A model is a name in runs/ckpt_exp (train_baseline.py) or a checkpoint path (e.g. artifacts/checkpoints/gnn_brick.pt).
Output: runs/exp/retriever_eval_baselines.json and a markdown table on stdout.
"""
import argparse
import collections
import json
import time
from pathlib import Path

import torch

import harness as X  # first: puts the repository root on sys.path
import encoders

COLS = ["node_recall@10", "node_recall@50", "edge_recall@50", "edge_recall@200",
        "path_hit@1", "path_hit@10", "answer_f1"]


def ckpt_path(name):
    p = Path(name)
    if p.suffix == ".pt" and p.exists():
        return p
    if (X.CKPT / f"{name}.pt").exists():
        return X.CKPT / f"{name}.pt"
    raise FileNotFoundError(f"{name}: not a checkpoint path and not in {X.CKPT}")


def table(summary, strata=("brick", "s223", "all")):
    lines = []
    for st in strata:
        lines += [f"\n### {st}\n", "| model | params | " + " | ".join(COLS) + " |", "|---|---:|" + "---:|" * len(COLS)]
        for m, v in summary.items():
            r = v.get(st)
            if r:
                cells = [f"{r[c]:.3f}" if isinstance(r.get(c), float) else "–" for c in COLS]
                lines.append(f"| {m} | {v['params']:,} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=["contextgnn", "compgcn_l2", "compgcn_l6", "gcn_norel_l6",
                                                    "mlp_text", "compgcn_qc_l2", "compgcn_qc_l6"])
    ap.add_argument("--prep", default="brick", help="prepared samples: name under runs/prep or a path")
    ap.add_argument("--sources", nargs="*", default=["b2s"])
    ap.add_argument("--knn", action="store_true", help="also score Text-kNN (needs --graphs)")
    ap.add_argument("--graphs", help="retriever.graph output with node / relation texts, for --knn")
    ap.add_argument("--split", default="test")
    ap.add_argument("--strata", nargs="*", help="only buildings of these strata (e.g. buildgraph mortar-brick)")
    ap.add_argument("--buildings-limit", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(X.OUT / "retriever_eval_baselines.json"))
    a = ap.parse_args()
    dev = torch.device(a.device)
    pdir = X.prep_dir(a.prep)
    qe = X.qemb(pdir)
    models = {Path(n).stem: encoders.load(ckpt_path(n), dev)[0] for n in a.models}
    params = {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}
    if a.knn:
        params["text-kNN"] = 0
    rows = {m: collections.defaultdict(list) for m in params}
    t0 = time.time()
    names = X.split()[a.split]
    for b in names[:a.buildings_limit] if a.buildings_limit else names:
        d = X.load(pdir, [b], a.sources)
        if not d or (a.strata and d[0]["stratum"] not in a.strata):
            continue
        d = d[0]
        g, st = X.to_dev(d, dev), d["stratum"]
        for name, model in models.items():
            rows[name][st] += X.eval_rows(model, g, d["samples"], qe, dev)
        if a.knn:
            rows["text-kNN"][st] += X.knn_rows(g, torch.load(Path(a.graphs) / f"{b}.pt", weights_only=False),
                                               d["samples"], qe, dev)
        print(f"{b} ({st}, {len(d['samples'])} q) {time.time() - t0:.0f}s", flush=True)
    summary = {}
    for m in rows:
        brick = [r for s in X.BRICK_STRATA for r in rows[m].get(s, [])]
        summary[m] = {"params": params[m], "all": X.summarize([r for v in rows[m].values() for r in v]),
                      **({"brick": X.summarize(brick)} if brick else {}),
                      **{k: X.summarize(v) for k, v in rows[m].items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=1)
    print(table(summary))


if __name__ == "__main__":
    main()
