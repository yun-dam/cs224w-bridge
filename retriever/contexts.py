"""Graph contexts for the BuildingQA questions.

  E1  triples retrieved by text similarity to the question (2000 tokens), from the "deepest" entity graph.
  E5  whole-building schema skeleton (retriever.skeleton).
  E9  E5 skeleton plus executed query candidates with sample rows and attribute menus.
Brick buildings: "deepest" graphs, relation skeleton, GNN beam candidates (gnn_brick), 5000 tokens in total.
ASHRAE 223P buildings: "specific" graphs, coverage skeleton, query-template candidates (qt_s223, anchors biased
by gnn_s223) followed by GNN beam candidates (gnn_s223), 8500 tokens in total.

python -m retriever.contexts [--configs E1 E5 E9] [--buildings ...] [--out runs/contexts/buildingqa]
Output: <out>/contexts_<config>.json, {question key: {"block", "tokens", ...}}; existing entries of other
questions are kept.
"""
import argparse
import collections
import json
import time

import numpy as np
import torch

from common import buildingqa as bq
from common.rdf import ROOT
from retriever import paths
from retriever.beam import BuildingResources, gnn_candidates, menu_line
from retriever.model import load_model
from retriever.retrieve import TripleIndex, knn_context, load_graph, n_tokens
from retriever.skeleton import coverage_skeleton, relation_skeleton

CKPT = ROOT / "artifacts" / "checkpoints"
E9_BUDGET = {"brick": 5000, "s223": 8500}
TYPING = {"brick": "deepest", "s223": "specific"}
SKELETON = {"brick": relation_skeleton, "s223": coverage_skeleton}
E9_HEAD = [
    "## Candidate query skeletons proposed by the graph retriever (already executed on this graph)",
    "Ranked by the retriever's relevance to the question (paths of up to 7 hops). Each candidate lists an"
    " attribute menu: literal-valued properties actually present on the entities of each variable"
    " (direct, or via an untyped / external-reference node), with coverage and an example value,"
    " best-scored first. Use, combine or extend candidates; add the attribute columns the question asks for."]


def e9_block(skeleton, cands, ig, budget):
    """Skeleton plus as many candidates as fit; a candidate that does not fit is shown with the top 3 menu
    entries of its projected variables only."""
    used = n_tokens(skeleton) + n_tokens("\n".join(E9_HEAD)) + 10
    parts, shown = list(E9_HEAD), []
    for i, c in enumerate(cands, 1):
        body = c["sparql"].split("SELECT", 1)[1]
        txt = (f"### Candidate {i} ({c['hops']} hops): {c['n_rows']} rows; columns {', '.join('?' + x for x in c['cols'])}\n"
               f"SELECT{body}\nsample: " + " | ".join(", ".join(r) for r in c["sample"])
               + ("\nattribute menu:\n" + "\n".join(menu_line(ig, v, n, m) for v, n, m in c["menus"]) if c["menus"] else ""))
        if used + n_tokens(txt) > budget and shown:
            txt = (txt.split("\nattribute menu:")[0] + "\nattribute menu:\n"
                   + "\n".join(menu_line(ig, v, n, m[:3]) for v, n, m in c["menus"] if v in c["cols"]))
            if used + n_tokens(txt) > budget:
                break
        parts.append(txt)
        used += n_tokens(txt)
        shown.append(c)
    return skeleton + "\n\n" + "\n".join(parts), shown


class Models:
    def __init__(self, a, dev):
        self.a, self.dev, self.cache = a, dev, {}

    def get(self, kind):
        if kind not in self.cache:
            if kind == "qt":
                from retriever.qt_model import load_qt
                self.cache[kind] = load_qt(self.a.qt_ckpt, self.dev)[0]
            else:
                self.cache[kind] = load_model(self.a.brick_ckpt if kind == "brick" else self.a.s223_ckpt, self.dev)[0]
        return self.cache[kind]


def e9_candidates(models, res, qres, question, stratum):
    if stratum == "brick":
        return gnn_candidates(models.get("brick"), res, question)[0]
    from retriever.qt_decode import qt_candidates
    gnn = models.get("s223")
    cands, _ = qt_candidates(models.get("qt"), qres, question, gnn=gnn, alpha=1.0, width=8, n_cand=8, len_alpha=0.0)
    seen = {c["sparql"] for c in cands}
    return cands + [c for c in gnn_candidates(gnn, res, question)[0] if c["sparql"] not in seen]


def building_contexts(b, items, configs, models, dev, outs):
    strat = bq.stratum(b)
    typing = TYPING[strat]
    if "E1" in configs:
        ig = load_graph(b, "deepest", dev, attributes=False)
        idx = TripleIndex(ig)
        for q in items:
            blk, info = knn_context(idx, ig, q["text"])
            outs["E1"][q["qkey"]] = {"block": blk, "tokens": info["tokens"], "n_triples": info["n_triples"]}
    if "E5" not in configs and "E9" not in configs:
        return
    skel = SKELETON[strat](load_graph(b, typing, dev, attributes=False))
    if "E5" in configs:
        for q in items:
            outs["E5"][q["qkey"]] = {"block": skel, "tokens": n_tokens(skel)}
    if "E9" in configs:
        res = BuildingResources(b, typing, dev)
        qres = None
        if strat == "s223":
            from retriever.qt_decode import QTResources
            qres = QTResources(b, res, dev)
        for q in items:
            cands = e9_candidates(models, res, qres, q["text"], strat)
            blk, shown = e9_block(skel, cands, res.ig, E9_BUDGET[strat])
            outs["E9"][q["qkey"]] = {"block": blk, "tokens": n_tokens(blk), "n_candidates": len(shown),
                                     "candidates": [c["sparql"] for c in shown]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="*", default=["E1", "E5", "E9"], choices=["E1", "E5", "E9"])
    ap.add_argument("--buildings", nargs="*", default=list(bq.BUILDINGS), choices=list(bq.BUILDINGS))
    ap.add_argument("--out", default=str(paths.CONTEXT_DIR / "buildingqa"))
    ap.add_argument("--brick-ckpt", default=str(CKPT / "gnn_brick.pt"))
    ap.add_argument("--s223-ckpt", default=str(CKPT / "gnn_s223.pt"))
    ap.add_argument("--qt-ckpt", default=str(CKPT / "qt_s223.pt"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    by_b = collections.defaultdict(list)
    for q in bq.questions():
        by_b[q["building"]].append(q)
    models = Models(a, dev)
    outs = {c: {} for c in a.configs}
    for b in a.buildings:
        t0 = time.time()
        building_contexts(b, by_b[b], a.configs, models, dev, outs)
        print(f"{b}: {len(by_b[b])} questions ({time.time() - t0:.0f}s)", flush=True)
    for c, d in outs.items():
        f = out_dir / f"contexts_{c}.json"
        merged = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        merged.update(d)
        f.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
        tk = [v["tokens"] for v in d.values()]
        print(f"{c}: {len(d)} contexts (file: {len(merged)}), tokens mean {np.mean(tk):.0f} max {max(tk)} -> {f}")


if __name__ == "__main__":
    main()
