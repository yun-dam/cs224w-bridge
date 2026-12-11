"""Training samples for the GNN retriever: one sample per (query, question text) on the graph tensors.

Sources per building: the Build2SPARQL labels (runs/labels), and for train / val buildings the synthetic
queries (runs/synth, runs/synth_long). Each sample holds the question index, the gold nodes, edges, answer
nodes and answer columns, and, when the query's class-level path P_inst exists in the building's class graph,
the gold path with up to 63 sibling paths (same start class, up to 7 hops) and the instance edges of each step.

Long-path synthetic queries contribute their template question; --paraphrase-long keeps all their phrasings
for the given buildings (the 223P samples use the group long_paraphrased of retriever/data/buildings.json).

python -m retriever.prep --typing deepest --out brick
python -m retriever.prep --typing specific --paraphrase-long long_paraphrased --out s223
Output: runs/prep/<out>/<building>.pt and runs/prep/<out>/qemb.pt (question embeddings)
"""
import argparse
import collections
import json
import random
import time

import torch

from retriever import paths
from retriever.graph import embed, schema_graph

MAX_PATH_LEN = 7
N_CANDS = 63
EDGES_PER_STEP = 32
KEEP = ["x", "edge_index", "edge_type", "rel_x", "rel_graph", "rel_graph_type", "n_fwd_edges",
        "n_inst", "n_attr", "is_class", "is_attr", "primary_type", "stratum"]


def enum_paths(adj, start, max_len, cap=4000):
    """Class-level walks from start of up to max_len steps without repeated classes."""
    out, stack = [], [((start,), ())]
    while stack and len(out) < cap:
        nodes, rels = stack.pop()
        if rels:
            out.append((nodes, rels))
        if len(rels) < max_len:
            for r, b in adj.get(nodes[-1], ()):
                if b in nodes:
                    continue
                stack.append((nodes + (b,), rels + (r,)))
    return out


def path_key(nodes, rels):
    return tuple(x for pair in zip(nodes, rels + (None,)) for x in pair)[:-1]


def gold_path(rec, cidx, pid):
    """P_inst = [C0, p1, d1, C1, ..., pk, dk, Ck] -> (class node ids, relation ids)."""
    p = rec.get("P_inst")
    if not p or (len(p) - 1) % 3:
        return None
    cls, preds, dirs = p[0::3], p[1::3], p[2::3]
    if any(c not in cidx for c in cls) or any(x not in pid for x in preds) or len(preds) > MAX_PATH_LEN:
        return None
    return tuple(cidx[c] for c in cls), tuple(2 * pid[x] + (0 if d == 1 else 1) for x, d in zip(preds, dirs))


def candidates(adj, steps, gold, rng, n):
    """Sibling paths: same end class first, then paths of the gold length mixed with the rest."""
    nodes, rels = gold
    L = len(rels)
    allp = enum_paths(adj, nodes[0], min(MAX_PATH_LEN, L + 1))
    gk = path_key(nodes, rels)
    same_end = [p for p in allp if p[0][-1] == nodes[-1] and path_key(*p) != gk]
    same_len = [p for p in allp if p[0][-1] != nodes[-1] and len(p[1]) == L]
    other = [p for p in allp if p[0][-1] != nodes[-1] and len(p[1]) != L]
    for x in (same_end, same_len, other):
        rng.shuffle(x)
    sib = (same_end + same_len[: n // 3] + other + same_len[n // 3:])[:n]
    return [p for p in sib if all((p[0][i], p[1][i], p[0][i + 1]) in steps for i in range(len(p[1])))]


def path_edges(path, steps, rng):
    nodes, rels = path
    out = []
    for i, r in enumerate(rels):
        es = steps.get((nodes[i], r, nodes[i + 1]), [])
        if len(es) > EDGES_PER_STEP:
            es = rng.sample(es, EDGES_PER_STEP)
        out.append(es)
    return out


def _load(path, source, template_only):
    if not path.exists():
        return []
    out = []
    for r in json.loads(path.read_text())["queries"]:
        qs = [r["template"]] if template_only else r["questions"]
        out.append(dict(r, source=source, questions=qs, n_hops=len(r.get("P_ast") or [])))
    return out


def records(b, paraphrase_long=True):
    """Labelled queries of a building: Build2SPARQL, plus synthetic queries for train / val buildings."""
    out = _load(paths.LABEL_DIR / f"{b}.json", "b2s", False)
    if paths.split_of(b):
        out += _load(paths.SYNTH_DIR / f"{b}.json", "synth", False)
        out += _load(paths.SYNTH_LONG_DIR / f"{b}.json", "synth_long", not paraphrase_long)
    return out


def prep_building(b, typing, recs, qtext_index):
    g = torch.load(paths.graph_path(b, typing), weights_only=False)
    idx = {n: i for i, n in enumerate(g["node_ids"])}
    names = g["rel_names"]
    preds = [n for n in names if not n.startswith("^")]
    pid = {p: i for i, p in enumerate(preds)}
    cidx = {n: idx[n] for n in g["node_ids"][g["n_inst"]:]}
    E = g["n_fwd_edges"]
    ei, et = g["edge_index"], g["edge_type"]
    emap = {(int(ei[0, e]), int(et[e]), int(ei[1, e])): e for e in range(E)}
    steps, adj = schema_graph(g)
    rng = random.Random(0)
    samples = []
    for rec in recs:
        nodes = sorted({idx[n] for n in rec["Y_V"] if n in idx})
        edges = sorted({emap[k] for s, p, o in rec["Y_E"]
                        if s in idx and o in idx and p in pid and (k := (idx[s], 2 * pid[p], idx[o])) in emap})
        ans = sorted({idx[n] for n in rec["Y_ans"] if n in idx})
        if not nodes:
            continue
        cols = [sorted({idx[n] for n in rec.get("Y_ans_cols", {}).get(v, []) if n in idx}) for v in rec["proj"]]
        path, plen = None, 0
        gp = gold_path(rec, cidx, pid)
        if gp and all((gp[0][i], gp[1][i], gp[0][i + 1]) in steps for i in range(len(gp[1]))):
            allp = [gp] + candidates(adj, steps, gp, rng, N_CANDS)
            path = {"paths": [(list(p[0]), list(p[1])) for p in allp],
                    "edges": [path_edges(p, steps, rng) for p in allp]}
            plen = len(gp[1])
        for reg, qt in enumerate(rec["questions"]):
            samples.append({"qid": rec["query_id"], "reg": reg + 1, "q_idx": qtext_index[qt],
                            "nodes": nodes, "edges": edges, "ans": ans, "cols": cols,
                            "weight": rec.get("weight", 1.0), "path": path, "path_len": plen,
                            "n_hops": rec["n_hops"], "pattern": rec["pattern_type"], "source": rec["source"],
                            "lit_cols": [i for i, v in enumerate(rec["proj"]) if v in rec.get("lit_vars", [])]})
    out = {k: g[k] for k in KEEP}
    out["building"] = b
    out["samples"] = samples
    return out


def main(buildings, typing, out_name, paraphrase_long=()):
    out_dir = paths.PREP_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [b for b in buildings if paths.graph_path(b, typing).exists()]
    recs = {b: records(b, b in paraphrase_long) for b in pending}
    texts = sorted({q for rs in recs.values() for r in rs for q in r["questions"]})
    torch.save({"texts": texts, "emb": embed(texts).half()}, out_dir / "qemb.pt")
    qtext_index = {t: i for i, t in enumerate(texts)}
    stats = collections.defaultdict(collections.Counter)
    t0 = time.time()
    for b in pending:
        d = prep_building(b, typing, recs[b], qtext_index)
        torch.save(d, out_dir / f"{b}.pt")
        st = stats[paths.split_of(b)]
        for s in d["samples"]:
            st[f"{s['source']}_samples"] += 1
            st[f"{s['source']}_with_path"] += bool(s["path"])
            st[f"{s['source']}_hops>=4"] += s["n_hops"] >= 4
    print(f"prepared {len(pending)} buildings in {time.time() - t0:.0f}s; {len(texts)} question texts -> {out_dir}")
    for k, v in stats.items():
        print(k, dict(sorted(v.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training"])
    ap.add_argument("--typing", choices=paths.TYPINGS, required=True)
    ap.add_argument("--out", required=True, help="output directory name under runs/prep")
    ap.add_argument("--paraphrase-long", nargs="*", default=[],
                    help="buildings or groups whose long-path synthetic queries keep all phrasings")
    a = ap.parse_args()
    main(paths.expand(a.buildings), a.typing, a.out, set(paths.expand(a.paraphrase_long)))
