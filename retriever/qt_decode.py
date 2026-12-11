"""Query-template candidates for E9 on ASHRAE 223P buildings.

The decoder's beam search (width 8) proposes action sequences; the first anchor is biased by
alpha * log(max GNN node probability among the class's instances). The finished queries (distinct
signatures), plus up to two UNIONs of top queries sharing the anchor class, are executed; queries returning
rows no earlier candidate returned are kept (at most 8), with sample rows and attribute menus as in
retriever.beam.
"""
import re
import time

import torch

from common.rdf import term_str
from retriever import paths
from retriever import qt_graph as Q
from retriever.beam import attribute_menu, row_signature, run_rows, with_all_variables
from retriever.graph import embed
from retriever.qt_model import SC_KEYS, beam_decode, question_tokens
from retriever.retrieve import node_scores


class QTResources:
    """Schema graph of a building and, per class token, its instances in the GNN graph."""

    def __init__(self, b, res, dev):
        self.b, self.res, self.dev = b, res, dev
        self.schema = torch.load(paths.qt_schema_path(b), weights_only=False)
        self.sc = Q.Schema(self.schema)
        self.sc_t = {k: self.schema[k].to(dev) for k in SC_KEYS}
        g = res.ig.g
        pt = g["primary_type"].tolist()
        node_of_cls = {}
        for i, c in enumerate(pt):
            if c >= 0:
                node_of_cls.setdefault(g["node_ids"][c], []).append(i)
        self.cls_nodes = {t: node_of_cls.get(self.sc.iri[t], []) for t in self.sc.classes()}


@torch.no_grad()
def anchor_bias(gnn, qres, question, alpha=1.0):
    if gnn is None or alpha == 0:
        return {}
    ig = qres.res.ig
    q = embed([question]).to(ig.dev)
    out = node_scores(gnn, ig, q)
    prob = torch.sigmoid(out["node_logit"][0]).cpu()
    bias = {}
    for t, nodes in qres.cls_nodes.items():
        if nodes:
            bias[t] = alpha * float(torch.log(prob[nodes].max().clamp(min=1e-4)))
    return bias


@torch.no_grad()
def qt_candidates(model, qres, question, gnn=None, alpha=1.0, width=8, n_out=16, n_cand=8, len_alpha=0.0):
    t0 = time.time()
    sc, res, dev = qres.sc, qres.res, qres.dev
    qtok, qmask = question_tokens([question], dev)
    h, e, mem, mask = model.encode(qres.sc_t, qtok, qmask)
    bias = anchor_bias(gnn, qres, question, alpha)
    outs = beam_decode(model, sc, h[0], e[0], mem[0], mask[0], width=width, anchor_bias=bias, n_out=n_out, len_alpha=len_alpha)
    pfx = dict(res.ig.pfx.items)
    if gnn is not None:
        q = embed([question]).to(res.ig.dev)
        ans_prob = torch.sigmoid(node_scores(gnn, res.ig, q)["ans_logit"][0]).cpu()
    else:
        ans_prob = torch.zeros(len(res.ig.g["node_ids"]))
    items = [(lp, st, acts, Q.to_sparql(sc, st, res.ig.pfx.c, pfx)) for lp, st, acts in outs]
    items += union_items(sc, items[:6], res.ig.pfx.c, pfx)
    cands, seen = [], set()
    for lp, st, acts, sparql in items:
        names_p, rows_p = run_rows(res.store, sparql)
        if not rows_p:
            continue
        sig = row_signature(names_p, rows_p)
        if sig in seen:
            continue
        seen.add(sig)
        vnames = Q.var_names(sc, st)
        if "UNION" in sparql:
            vnames = [v for v in vnames if "?" + v + " " in sparql.split("WHERE", 1)[1]]
        _, rows_a = run_rows(res.store, with_all_variables(sparql, vnames))
        menus = []
        for v, c in zip(Q.var_names(sc, st), st.var_cls):
            if sc.kind[c] != Q.K_CLASS or v not in vnames:
                continue
            ents = list(dict.fromkeys(term_str(r[v]) for r in rows_a if r[v] is not None))[:200]
            menus.append((v, len(ents), attribute_menu(res, ans_prob, ents)))
        sample = [[res.ig.pfx.c(term_str(r[n]))[:60] if r[n] is not None else "" for n in names_p] for r in rows_p[:3]]
        cands.append({"key": [Q.OPS[a[0]] + f"({a[1]},{a[2]})" for a in acts] + (["UNION"] if "UNION" in sparql else []),
                      "hops": len(st.triples),
                      "sparql": sparql, "n_rows": len(rows_p), "cols": names_p, "sample": sample, "menus": menus,
                      "score": float(lp)})
        if len(cands) >= n_cand:
            break
    return cands, time.time() - t0


def union_items(sc, items, pfx, prefixes, max_out=2):
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            lp1, st1, a1, q1 = items[i]
            lp2, st2, a2, q2 = items[j]
            if not st1.var_cls or not st2.var_cls or st1.var_cls[0] != st2.var_cls[0]:
                continue
            if st1.signature(sc)[1:] == st2.signature(sc)[1:]:
                continue
            cols1 = q1.split("SELECT DISTINCT ", 1)[1].split(" WHERE", 1)[0].split()
            cols2 = q2.split("SELECT DISTINCT ", 1)[1].split(" WHERE", 1)[0].split()
            if not cols1 or not cols2:
                continue
            body1 = q1.split("WHERE", 1)[1].strip()[1:-1].strip()
            body2 = q2.split("WHERE", 1)[1].strip()[1:-1].strip()
            ren = {v: v + "_b" for v in Q.var_names(sc, st2)[1:]}

            def rn(txt):
                for v, w in sorted(ren.items(), key=lambda kv: -len(kv[0])):
                    txt = re.sub(r"\?" + re.escape(v) + r"\b", "?" + w, txt)
                return txt

            body2r = rn(body2)
            cols2r = [rn(c) for c in cols2]
            anchor = "?" + Q.var_names(sc, st1)[0]
            cols = [c for c in cols1 if c in cols2r]
            if anchor not in cols:
                cols = [anchor] + cols
            pre = q1.split("SELECT", 1)[0]
            sparql = (f"{pre}SELECT DISTINCT {' '.join(cols)} WHERE {{\n  {{\n  {body1}\n  }}\n  UNION\n  {{\n  "
                      f"{body2r}\n  }}\n}}")
            out.append(((lp1 + lp2) / 2, st1.copy(), a1 + [(Q.STOP, -1, -1)] + a2, sparql))
            if len(out) >= max_out:
                return out
    return out
