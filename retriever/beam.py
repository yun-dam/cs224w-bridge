"""GNN query candidates for E9: beam search over instance paths, lifted to class-level SPARQL queries.

The 3000 highest-scoring typed entities form the search space; the 10 best are seeds. Each beam step extends a
path by one edge, scored by the GNN edge head (accumulated logits), keeping the best `width` paths with
distinct class-level keys, up to 7 hops. Lifted paths are ranked by score / sqrt(hops); the top 5 plus two
paths of every length >= 3 (at most 16) are compiled to SPARQL, executed, and kept if they return rows that
no earlier candidate returned. Every candidate carries 3 sample rows and, per variable, an attribute menu:
literal-valued properties present on its entities (direct, or through an untyped / external-reference node)
with coverage, an example value and the GNN answer score.
"""
import collections
import time

import pyoxigraph as ox
import torch

from common.rdf import RDF_TYPE, make_store, run_with_timeout, tbox_path, term_str
from retriever import paths
from retriever.graph import attr_id, embed
from retriever.retrieve import compile_path_query, lift_key, load_graph, node_scores, path_var_names

QTIMEOUT = 10


class BuildingResources:
    """Attribute graph, Oxigraph store and object adjacency of one building."""

    def __init__(self, b, typing, dev):
        self.b = b
        self.ig = load_graph(b, typing, dev)
        nt = paths.clean_nt(b)
        self.store = make_store(nt, tbox_path(paths.stratum(b)))
        self.idx = {n: i for i, n in enumerate(self.ig.g["node_ids"])}
        self.lits = self.ig.lits
        self.obj = collections.defaultdict(list)
        self.typed = set()
        for t in ox.parse(path=str(nt), format=ox.RdfFormat.N_TRIPLES):
            if isinstance(t.object, ox.NamedNode):
                if t.predicate.value == RDF_TYPE:
                    self.typed.add(t.subject.value)
                else:
                    self.obj[t.subject.value].append((t.predicate.value, t.object.value))


def run_rows(store, sparql, cap=2000):
    """(projected variable names, rows) of a SELECT DISTINCT query, or (None, []) on error or timeout."""
    rows, err = run_with_timeout(store, sparql + f"\nLIMIT {cap}", QTIMEOUT)
    if err or rows is None:
        return None, []
    names = sparql.split("SELECT DISTINCT ", 1)[1].split(" WHERE", 1)[0].replace("?", "").split()
    return names, rows


def row_signature(names, rows):
    return (len(rows), frozenset(tuple(sorted(term_str(r[n]) for n in names if r[n] is not None))
                                 for r in rows[:50]))


def with_all_variables(sparql, names):
    """The same query projecting the given variables."""
    sel = sparql.split("SELECT DISTINCT ", 1)[1].split(" WHERE", 1)[0]
    return sparql.replace("SELECT DISTINCT " + sel, "SELECT DISTINCT " + " ".join("?" + v for v in names), 1)


def attribute_menu(res, ans_prob, entities, top=6):
    ig = res.ig
    stats = collections.defaultdict(lambda: {"n": 0, "ex": None, "score": 0.0, "kind": "lit"})
    for s in entities:
        seen = set()
        for p, v in res.lits.get(s, ()):
            a = attr_id(s, p, v)
            st = stats[(p,)]
            if (p,) not in seen:
                st["n"] += 1; seen.add((p,))
            st["ex"] = st["ex"] or v
            if a in res.idx:
                st["score"] = max(st["score"], float(ans_prob[res.idx[a]]))
        for p, o in res.obj.get(s, ()):
            if o in res.typed:
                continue
            if not o.startswith("urn:bnode:") and not res.lits.get(o) and not res.obj.get(o):
                st = stats[(p,)]
                st["kind"] = "iri"
                if (p,) not in seen:
                    st["n"] += 1; seen.add((p,))
                st["ex"] = st["ex"] or ig.pfx.c(o)
                if o in res.idx:
                    st["score"] = max(st["score"], float(ans_prob[res.idx[o]]))
                continue
            for p2, v in res.lits.get(o, ()):
                key = (p, p2)
                st = stats[key]
                if key not in seen:
                    st["n"] += 1; seen.add(key)
                st["ex"] = st["ex"] or v
                a = attr_id(o, p2, v)
                if a in res.idx:
                    st["score"] = max(st["score"], float(ans_prob[res.idx[a]]))
    out = [(k, d["kind"], d["n"], d["ex"], d["score"]) for k, d in stats.items()]
    out.sort(key=lambda x: (-x[4], -x[2], len(x[0])))
    return out[:top]


def menu_line(ig, var, n_ent, menu):
    parts = []
    for path, kind, n, ex, sc in menu:
        ps = "/".join(ig.pfx.c(p) for p in path)
        exs = ex if kind == "iri" else '"' + str(ex)[:40].replace("\n", " ") + '"'
        parts.append(f"{ps} e.g. {exs} ({n}/{n_ent})")
    return f"  ?{var}: " + (" | ".join(parts) if parts else "(no literal attributes)")


@torch.no_grad()
def beam_search(model, ig, out, seeds, allowed, width=16, max_hops=7, fanout=400):
    pt = ig.g["primary_type"]
    ei = ig.g["edge_index"]
    beams = [((s,), (), 0.0) for s in seeds]
    found = []
    for _ in range(max_hops):
        cand_e, cand_b = [], []
        for bi, (nodes, edges, sc) in enumerate(beams):
            for e in ig.out_edges.get(nodes[-1], [])[:fanout]:
                v = int(ei[1, e])
                if v in nodes or not allowed[v] or int(pt[v]) < 0:
                    continue
                cand_e.append(e)
                cand_b.append(bi)
        if not cand_e:
            break
        _, lg = model.edge_repr(out, 0, torch.tensor(cand_e, device=ig.dev), ig.t)
        scored = sorted(((beams[b][2] + l, b, e) for l, b, e in zip(lg.tolist(), cand_b, cand_e)), reverse=True)
        seen, nb = set(), []
        for sc, b, e in scored[: width * 6]:
            nodes, edges, _ = beams[b]
            cand = (nodes + (int(ei[1, e]),), edges + (e,), sc)
            key = lift_key(ig, cand[0], cand[1])
            if key in seen:
                continue
            seen.add(key)
            nb.append(cand)
            if len(nb) >= width:
                break
        beams = nb
        found += beams
    return found


def select_paths(agg, n_top=5, per_len=2, max_total=16):
    ranked = sorted(agg.items(), key=lambda kv: -kv[1])
    sel = [k for k, _ in ranked[:n_top]]
    by_len = collections.defaultdict(list)
    for k, _ in ranked:
        by_len[len(k) // 2].append(k)
    for L in sorted(by_len):
        if L >= 3:
            sel += [k for k in by_len[L][:per_len] if k not in sel]
    sel = sorted(set(sel), key=lambda k: -agg[k])
    return sel[:max_total]


@torch.no_grad()
def gnn_candidates(model, res, question, max_hops=7, n_cand=8, n_allowed=3000, width=16):
    ig = res.ig
    t0 = time.time()
    q = embed([question]).to(ig.dev)
    out = node_scores(model, ig, q)
    nl = out["node_logit"][0]
    ent = torch.zeros_like(nl, dtype=torch.bool)
    ent[:ig.g["n_inst"]] = True
    ent &= ~ig.is_attr.to(nl.device)
    ent &= (ig.g["primary_type"] >= 0).to(nl.device)
    score = nl.masked_fill(~ent, -1e9)
    k = min(n_allowed, int(ent.sum()))
    allowed = torch.zeros_like(ent)
    allowed[score.topk(k).indices] = True
    allowed = allowed.cpu().tolist()
    seeds = score.topk(min(10, k)).indices.tolist()
    beams = beam_search(model, ig, out, seeds, allowed, width=width, max_hops=max_hops)
    agg = {}
    for nodes, edges, sc in beams:
        key = lift_key(ig, nodes, edges)
        if any(key[i] < 0 for i in range(0, len(key), 2)):
            continue
        agg[key] = max(agg.get(key, -1e9), sc / max(1, len(edges)) ** 0.5)
    sel = select_paths(agg)
    ans_prob = torch.sigmoid(out["ans_logit"][0]).cpu()
    pt = ig.g["primary_type"]
    ent_ans = ans_prob.masked_fill(~ent.cpu(), 0)
    ans_classes = {int(pt[i]) for i in ent_ans.topk(min(30, ent_ans.numel())).indices.tolist() if int(pt[i]) >= 0}
    pfx = dict(ig.pfx.items)
    cands, seen = [], set()
    for key in sel:
        if tuple(reversed(key)) in seen:
            continue
        seen.add(key)
        sparql = compile_path_query(ig, key, ans_classes, pfx)
        names_p, rows_p = run_rows(res.store, sparql)
        if not rows_p:
            continue
        sig = row_signature(names_p, rows_p)
        if sig in seen:
            continue
        seen.add(sig)
        vnames = path_var_names(ig, key)
        _, rows_a = run_rows(res.store, with_all_variables(sparql, vnames))
        menus = []
        for v in vnames:
            ents = list(dict.fromkeys(term_str(r[v]) for r in rows_a if r[v] is not None))[:200]
            menus.append((v, len(ents), attribute_menu(res, ans_prob, ents)))
        sample = [[ig.pfx.c(term_str(r[n]))[:60] if r[n] is not None else "" for n in names_p] for r in rows_p[:3]]
        cands.append({"key": list(key), "hops": len(key) // 2, "sparql": sparql, "n_rows": len(rows_p),
                      "cols": names_p, "sample": sample, "menus": menus, "score": agg[key]})
        if len(cands) >= n_cand:
            break
    return cands, time.time() - t0
