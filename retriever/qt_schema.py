"""Schema graph of a building for the query-template decoder (retriever.qt_graph), from the "specific" graph.

Tokens: primary classes (most instances first), predicates, LIT, IRI, up to 200 named values (most referenced
first) and untyped intermediate nodes; token features are the graph's text vectors (an untyped node gets the
mean of its class and predicate). Steps carry the log edge count.

python -m retriever.qt_schema [--buildings training buildingqa] [--force]
Output: runs/qt/schema/<building>.pt
"""
import argparse
import collections
import math
import time

import pyoxigraph as ox
import torch

from common.rdf import RDF_TYPE, SUBCLASS
from retriever import paths

VALUE_MAX = 200
KIND = {"class": 0, "pred": 1, "value": 2, "untyped": 3, "LIT": 4, "IRI": 5}


def untyped_key(cls_iri, pred_iri):
    return f"UNTYPED[{cls_iri} --{pred_iri}-->]"


def build(b):
    g = torch.load(paths.graph_path(b, "specific"), weights_only=False)
    nt = paths.clean_nt(b)
    ids = g["node_ids"]
    idx = {n: i for i, n in enumerate(ids)}
    pt = g["primary_type"].tolist()
    is_class = g["is_class"].tolist()
    is_attr = g["is_attr"].tolist()
    prim = {ids[i]: ids[pt[i]] for i in range(len(ids)) if pt[i] >= 0 and not is_class[i] and not is_attr[i]}
    out_obj = collections.defaultdict(list)
    out_lit = collections.defaultdict(list)
    indeg = collections.Counter()
    for t in ox.parse(path=str(nt), format=ox.RdfFormat.N_TRIPLES):
        s, p = t.subject.value, t.predicate.value
        if p in (RDF_TYPE, SUBCLASS):
            continue
        if isinstance(t.object, ox.Literal):
            out_lit[s].append(p)
        elif isinstance(t.object, ox.NamedNode):
            out_obj[s].append((p, t.object.value))
            indeg[t.object.value] += 1
    n_inst = collections.Counter(prim.values())
    toks, tok_idx = [], {}

    def add(kind, iri, node=None):
        if iri in tok_idx:
            return tok_idx[iri]
        tok_idx[iri] = len(toks)
        toks.append({"kind": kind, "iri": iri, "node": node})
        return tok_idx[iri]

    for c in sorted(n_inst, key=lambda c: (-n_inst[c], c)):
        add("class", c, idx.get(c))
    preds = sorted({p for s in out_obj for p, _ in out_obj[s]} | {p for s in out_lit for p in out_lit[s]})
    for p in preds:
        add("pred", p)
    add("LIT", "LIT")
    add("IRI", "IRI")
    vals = [o for o in indeg if o not in prim and o in idx and not is_class[idx[o]] and not is_attr[idx[o]]
            and not out_obj.get(o) and not out_lit.get(o) and not o.startswith("urn:bnode:")]
    vals.sort(key=lambda o: (-indeg[o], o))
    for o in vals[:VALUE_MAX]:
        add("value", o, idx[o])
    steps = collections.Counter()
    for s, pairs in out_obj.items():
        a = prim.get(s)
        if a is None:
            continue
        ta = tok_idx[a]
        for p, o in pairs:
            tp = tok_idx[p]
            b_ = prim.get(o)
            if b_ is not None:
                steps[(ta, tp, tok_idx[b_])] += 1
            elif o in tok_idx and toks[tok_idx[o]]["kind"] == "value":
                steps[(ta, tp, tok_idx[o])] += 1
                steps[(ta, tp, tok_idx["IRI"])] += 1
            elif not out_obj.get(o) and not out_lit.get(o):
                steps[(ta, tp, tok_idx["IRI"])] += 1
            elif out_obj.get(o) or out_lit.get(o):
                u = add("untyped", untyped_key(a, p))
                steps[(ta, tp, u)] += 1
                for p2 in out_lit.get(o, ()):
                    steps[(u, tok_idx[p2], tok_idx["LIT"])] += 1
                for p2, o2 in out_obj.get(o, ()):
                    b2 = prim.get(o2)
                    if b2 is not None:
                        steps[(u, tok_idx[p2], tok_idx[b2])] += 1
                    elif o2 in tok_idx and toks[tok_idx[o2]]["kind"] == "value":
                        steps[(u, tok_idx[p2], tok_idx[o2])] += 1
                        steps[(u, tok_idx[p2], tok_idx["IRI"])] += 1
                    elif not out_obj.get(o2) and not out_lit.get(o2):
                        steps[(u, tok_idx[p2], tok_idx["IRI"])] += 1
    for s, ps in out_lit.items():
        a = prim.get(s)
        if a is None:
            continue
        for p in ps:
            steps[(tok_idx[a], tok_idx[p], tok_idx["LIT"])] += 1
    src, prd, dst, inv, cnt = [], [], [], [], []
    for (a, p, b_), n in sorted(steps.items()):
        src.append(a); prd.append(p); dst.append(b_); inv.append(0); cnt.append(n)
        if toks[b_]["kind"] in ("class", "untyped"):
            src.append(b_); prd.append(p); dst.append(a); inv.append(1); cnt.append(n)
    x = torch.zeros(len(toks), 384)
    rel_idx = {n: i for i, n in enumerate(g["rel_names"])}
    for i, t in enumerate(toks):
        if t["kind"] in ("class", "value") and t["node"] is not None:
            x[i] = g["x"][t["node"]].float()
        elif t["kind"] == "pred" and t["iri"] in rel_idx:
            x[i] = g["rel_x"][rel_idx[t["iri"]]].float()
        elif t["kind"] == "untyped":
            m = t["iri"][len("UNTYPED["):-len("-->]")].split(" --")
            x[i] = 0.5 * (x[tok_idx[m[0]]] + x[tok_idx[m[1]]])
    logn = torch.tensor([math.log1p(n_inst.get(t["iri"], 0)) if t["kind"] == "class" else 0.0 for t in toks])
    return {"building": b, "stratum": paths.stratum(b), "tok_iri": [t["iri"] for t in toks],
            "tok_kind": torch.tensor([KIND[t["kind"]] for t in toks]),
            "tok_node": [t["node"] if t["node"] is not None else -1 for t in toks],
            "tok_x": x.half(), "tok_logn": logn,
            "step_src": torch.tensor(src), "step_pred": torch.tensor(prd), "step_dst": torch.tensor(dst),
            "step_inv": torch.tensor(inv), "step_logcnt": torch.tensor([math.log1p(c) for c in cnt]),
            "n_inst": {c: n for c, n in n_inst.items()}}


def main(buildings, force=False):
    t0 = time.time()
    for b in buildings:
        out = paths.qt_schema_path(b)
        if out.exists() and not force:
            continue
        if not paths.graph_path(b, "specific").exists():
            print(f"{b}: no graph, skipped", flush=True)
            continue
        s = build(b)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(s, out)
        kinds = collections.Counter(s["tok_kind"].tolist())
        print(f"{b}: tokens={len(s['tok_iri'])} {dict(kinds)} steps={len(s['step_src'])} {time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training", "buildingqa"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(paths.expand(a.buildings), a.force)
