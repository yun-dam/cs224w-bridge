"""Inference-time access to a building graph: prefixes, graph tensors, GNN node scores, text-similarity
retrieval (E1) and SPARQL compilation of class-level paths."""
import collections
import re
import time

import pyoxigraph as ox
import torch
from torch_geometric.utils import k_hop_subgraph

from common.rdf import BRICK, RDF_TYPE, S223, SUBCLASS, local_name
from retriever import paths
from retriever.graph import embed, schema_graph

CHARS_PER_TOKEN = 4
E1_BUDGET = 2000
GT_KEYS = ["x", "edge_index", "edge_type", "rel_x", "rel_graph", "rel_graph_type"]
STD = {
    "brick": BRICK, "s223": S223, "ref": "https://brickschema.org/schema/Brick/ref#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "qudt": "http://qudt.org/schema/qudt/", "unit": "http://qudt.org/vocab/unit/",
    "quantitykind": "http://qudt.org/vocab/quantitykind/", "xsd": "http://www.w3.org/2001/XMLSchema#",
}


def n_tokens(s):
    return len(s) // CHARS_PER_TOKEN


class Prefixes:
    """Standard prefixes plus the prefixes declared in the building's Turtle file."""

    def __init__(self, ttl=None):
        self.map = dict(STD)
        if ttl:
            with open(ttl, encoding="utf-8") as f:
                for line in f:
                    m = re.match(r"\s*@?prefix\s+(\w*):\s*<([^>]+)>", line, re.I)
                    if m and m.group(2) not in self.map.values():
                        self.map[m.group(1) or "bldg"] = m.group(2)
        self.items = sorted(self.map.items(), key=lambda kv: -len(kv[1]))

    def c(self, iri):
        """Compact form of an IRI."""
        if iri.startswith("urn:bnode:"):
            return "[]"
        for p, ns in self.items:
            if iri.startswith(ns) and re.fullmatch(r"[\w\-\.]+", iri[len(ns):] or "x"):
                return f"{p}:{iri[len(ns):]}"
        return f"<{iri}>"


def literal_map(nt_path):
    lits = collections.defaultdict(list)
    for t in ox.parse(path=str(nt_path), format=ox.RdfFormat.N_TRIPLES):
        if isinstance(t.object, ox.Literal):
            lits[t.subject.value].append((t.predicate.value, t.object.value))
    return lits


class InfGraph:
    """Graph tensors on the device, class-level steps, out-edges and the literal values of each subject."""

    def __init__(self, g, prefixes, lits, dev):
        self.g = g
        self.pfx = prefixes
        self.dev = dev
        self.lits = lits
        self.t = {k: g[k].to(dev) for k in GT_KEYS}
        self.t["n_fwd_edges"] = g["n_fwd_edges"]
        self.is_attr = g["is_attr"]
        names = g["rel_names"]
        self.steps, self.adj = schema_graph(g)
        self.skip_rel = {i for i, n in enumerate(names) if n.lstrip("^") in (RDF_TYPE, SUBCLASS)}
        ei, et = g["edge_index"], g["edge_type"]
        self.out_edges = collections.defaultdict(list)
        for e in range(ei.size(1)):
            if int(et[e]) not in self.skip_rel:
                self.out_edges[int(ei[0, e])].append(e)

    def rel_str(self, r):
        n = self.g["rel_names"][r]
        return ("^" + self.pfx.c(n[1:])) if n.startswith("^") else self.pfx.c(n)

    def node_str(self, i):
        return self.pfx.c(self.g["node_ids"][i])

    def cls_str(self, i):
        return self.pfx.c(self.g["node_ids"][i]) if i >= 0 else "?untyped"


def load_graph(b, typing, dev, attributes=True):
    f = paths.graph_path(b, typing, attributes)
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run python -m retriever.graph --buildings {b}")
    g = torch.load(f, weights_only=False)
    return InfGraph(g, Prefixes(paths.ttl(b)), literal_map(paths.clean_nt(b)), dev)


@torch.no_grad()
def node_scores(model, ig, q):
    """GNN outputs for one question; graphs above 100k edges are scored on the 4-hop region of the seeds."""
    t = ig.t
    E = t["n_fwd_edges"]
    if E > 100_000:
        cos = q @ t["x"].float().t()
        seeds = cos.topk(model.top_seeds, dim=1).indices[0]
        subset, sub_ei, _, emask = k_hop_subgraph(seeds, 4, t["edge_index"], relabel_nodes=True,
                                                  num_nodes=t["x"].size(0))
        sub = dict(t)
        sub["x"], sub["edge_index"], sub["edge_type"] = t["x"][subset], sub_ei, t["edge_type"][emask]
        sub["n_fwd_edges"] = 0
        out = model(sub, q)
        N = t["x"].size(0)
        full = {}
        for k in ("node_logit", "ans_logit"):
            v = torch.full((1, N), -1e4, device=q.device)
            v[0, subset] = out[k][0]
            full[k] = v
        h = torch.zeros(1, N, out["h"].size(-1), device=q.device)
        h[0, subset] = out["h"][0]
        full["h"], full["w"] = h, out["w"]
        return full
    return model(t, q)


def lift_key(ig, nodes, edges):
    """Class-level key (C0, r1, C1, ..., rk, Ck) of an instance path."""
    pt = ig.g["primary_type"]
    et = ig.g["edge_type"]
    return tuple(x for i, n in enumerate(nodes)
                 for x in ((int(pt[n]),) + ((int(et[edges[i]]),) if i < len(edges) else ())))


def var_name(cls_iri):
    ln = local_name(cls_iri)
    return "?" + re.sub(r"[^a-z0-9]+", "_", ln.lower()).strip("_")[:30]


def path_var_names(ig, key):
    names, used = [], collections.Counter()
    for i in range(0, len(key), 2):
        base = var_name(ig.g["node_ids"][key[i]])[1:] or "x"
        used[base] += 1
        names.append(base if used[base] == 1 else f"{base}{used[base]}")
    return names


def compile_path_query(ig, key, ans_classes, prefixes):
    """SELECT DISTINCT over a class-level path; projects the variables whose class is a likely answer class."""
    names = path_var_names(ig, key)
    pats = [f"?{names[0]} a {ig.cls_str(key[0])} ."]
    for j, i in enumerate(range(1, len(key), 2)):
        r = ig.g["rel_names"][key[i]]
        a, b = names[j], names[j + 1]
        pats.append(f"?{b} {ig.pfx.c(r[1:])} ?{a} ." if r.startswith("^") else f"?{a} {ig.pfx.c(r)} ?{b} .")
        pats.append(f"?{b} a {ig.cls_str(key[i + 1])} .")
    proj = [names[k] for k in range(len(names)) if key[2 * k] in ans_classes]
    if not proj:
        proj = [names[0], names[-1]] if len(names) > 1 else [names[0]]
    pre = "\n".join(f"PREFIX {p}: <{ns}>" for p, ns in prefixes.items())
    return (f"{pre}\nSELECT DISTINCT {' '.join('?' + v for v in dict.fromkeys(proj))} WHERE {{\n  "
            + "\n  ".join(pats) + "\n}")


# ----------------------------------------------------------------------------- E1: triples by text similarity
class TripleIndex:
    """Text embedding of every ABox triple ("<subject text> <relation text> <object text>")."""

    def __init__(self, ig):
        g = ig.g
        E = g["n_fwd_edges"]
        ei, et = g["edge_index"][:, :E], g["edge_type"][:E]
        texts, lines = [], []
        for e in range(E):
            s, o, r = int(ei[0, e]), int(ei[1, e]), int(et[e])
            texts.append(f"{g['texts'][s]} {g['rel_texts'][r]} {g['texts'][o]}"[:400])
            lines.append(f"{ig.node_str(s)} {ig.rel_str(r)} {ig.node_str(o)} .")
        self.texts, self.lines = texts, lines
        self.emb = embed(texts).to(ig.dev)
        self.ei = ei

    def rank(self, question):
        q = embed([question]).to(self.emb.device)
        return (self.emb @ q[0]).argsort(descending=True)


def knn_context(index, ig, question, budget=E1_BUDGET):
    t0 = time.time()
    order = index.rank(question).tolist()
    head = "## Relevant graph triples (retrieved for this question by text similarity)\n"
    lines, uris = [], set()
    used = n_tokens(head) + 100
    for e in order:
        ln = index.lines[e]
        if used + n_tokens(ln) > budget:
            break
        lines.append(ln)
        used += n_tokens(ln) + 1
        r = int(ig.g["edge_type"][e])
        uris.add(ig.pfx.c(ig.g["rel_names"][r].lstrip("^")))
        o = int(index.ei[1, e])
        if ig.g["is_class"][o]:
            uris.add(ig.node_str(o))
    block = head + "\n".join(lines) + "\nExact URIs present in this graph: " + ", ".join(sorted(uris))
    return block, {"latency_s": time.time() - t0, "n_triples": len(lines), "tokens": n_tokens(block),
                   "edges": order[: len(lines)]}
