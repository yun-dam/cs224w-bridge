"""Supervision from gold SPARQL queries: execute a query on a building graph and derive its labels.

For each query the SELECT * rewrite (capped at 5000 rows, 60 s timeout) is executed on the cleaned graph
(ABox + ontology, Oxigraph) and the bindings give
  Y_V     nodes touched by the query (instances, classes, attribute nodes of matched literals),
  Y_E     instance edges matched by its triple patterns (sequence paths of plain IRIs are walked in the ABox),
  Y_ans   answer nodes (projected IRIs, attribute nodes of projected literals), per column in Y_ans_cols,
  P_inst  the most frequent class-level path (primary types, deepest rule) if the entity edges form a chain,
  P_ast   the query's triple patterns at class level (its length is the hop count).
Up to 60 executable queries per building are kept (seeded sample); 223P connection-topology queries get
weight 0.5.

python -m retriever.labels [--buildings training] [--procs 8] [--force]
Output: runs/labels/<building>.json
"""
import argparse
import collections
import json
import multiprocessing as mp
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pyoxigraph as ox
from rdflib import URIRef, Variable
from rdflib.paths import MulPath, SequencePath
from rdflib.plugins.sparql import prepareQuery

from common.rdf import RDF_TYPE, SUBCLASS, make_store, read_nt, run_with_timeout, subclass_closure, tbox_path, tbox_triples
from retriever import paths
from retriever.graph import deepest_type, is_attr, kept_attr_ids, primary_types, attr_id

TIMEOUT = 60
ROW_CAP = 5000
MAX_Q = 60
RDF_TYPE_U = URIRef(RDF_TYPE)
SUBCLASS_U = URIRef(SUBCLASS)


# ----------------------------------------------------------------------------- query patterns
def _walk(node, out):
    if isinstance(node, dict):
        if node.get("triples") is not None and getattr(node, "name", "") == "BGP":
            out.extend(node["triples"])
        for v in node.values():
            _walk(v, out)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _walk(v, out)


def parse_patterns(sparql):
    """(edge patterns, type patterns, other patterns, projected variables)."""
    q = prepareQuery(sparql)
    triples = []
    _walk(q.algebra, triples)
    edges, types, other = [], [], []
    for s, p, o in triples:
        if isinstance(p, URIRef):
            if p == RDF_TYPE_U and isinstance(o, URIRef):
                types.append((s, o))
            else:
                edges.append((s, p, o))
        elif (isinstance(p, SequencePath) and len(p.args) == 2 and p.args[0] == RDF_TYPE_U
              and isinstance(p.args[1], MulPath) and p.args[1].path == SUBCLASS_U and isinstance(o, URIRef)):
            types.append((s, o))
        else:
            other.append((s, p, o))
    m = re.search(r"SELECT\s+(.+?)\s+WHERE", sparql, re.I | re.S)
    proj = re.findall(r"\?(\w+)", m.group(1)) if m else []
    body_vars = {str(t) for tr in triples for t in (tr[0], tr[2]) if isinstance(t, Variable)}
    proj = [v for v in dict.fromkeys(proj) if v in body_vars]
    return edges, types, other, proj


def select_star(sparql):
    """The same WHERE clause as SELECT * with a row cap."""
    m = re.search(r"\bSELECT\b", sparql, re.I)
    prefix = sparql[: m.start()]
    w = re.search(r"\bWHERE\s*\{", sparql[m.start():], re.I)
    start = m.start() + w.end() - 1
    depth = 0
    for i in range(start, len(sparql)):
        if sparql[i] == "{":
            depth += 1
        elif sparql[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    return f"{prefix}SELECT * WHERE {sparql[start:end + 1]} LIMIT {ROW_CAP}"


def chain_order(edges):
    """If the variable-variable edges form a simple path, its steps [(v0, p, dir, v1), ...]."""
    ve = [(str(s), str(p), str(o)) for s, p, o in edges if isinstance(s, Variable) and isinstance(o, Variable)]
    if not ve or len(ve) != len([e for e in edges if isinstance(e[0], Variable)]):
        return None
    adj = collections.defaultdict(list)
    for s, p, o in ve:
        adj[s].append((p, 1, o))
        adj[o].append((p, -1, s))
    if any(len(v) > 2 for v in adj.values()) or len(adj) != len(ve) + 1:
        return None
    ends = [v for v, n in adj.items() if len(n) == 1]
    if len(ends) != 2:
        return None
    start = sorted(ends, key=lambda v: -adj[v][0][1])[0]
    steps, prev, cur = [], None, start
    while True:
        nxt = [(p, d, o) for p, d, o in adj[cur] if o != prev]
        if not nxt:
            break
        p, d, o = nxt[0]
        steps.append((cur, p, d, o))
        prev, cur = cur, o
    return steps if len(steps) == len(ve) else None


# ----------------------------------------------------------------------------- per-building context
class Ctx:
    """Store, asserted types, ancestors, primary types, node set, out-adjacency and kept attribute ids."""

    def __init__(self, b, nt=None, typing="deepest"):
        self.b = b
        self.stratum = paths.stratum(b)
        self.nt = nt or paths.clean_nt(b)
        tb = tbox_path(self.stratum)
        self.abox = read_nt(self.nt)
        self.store = make_store(self.nt, tb)
        self.anc, _ = subclass_closure(tbox_triples(tb) + self.abox)
        self.types = collections.defaultdict(set)
        self.nodes = set()
        self.out = collections.defaultdict(list)
        for t in self.abox:
            s, p, o = t.subject.value, t.predicate.value, t.object
            self.nodes.add(s)
            if isinstance(o, ox.NamedNode):
                if p == RDF_TYPE:
                    self.types[s].add(o.value)
                else:
                    self.nodes.add(o.value)
            self.out[(s, p)].append(o)
        self.attr_ok = kept_attr_ids(self.abox)
        self.prim = primary_types(self.types, self.anc, tbox_triples(tb), typing)


def _seq_iris(p):
    if isinstance(p, SequencePath) and all(isinstance(a, URIRef) for a in p.args) and len(p.args) <= 3:
        return [str(a) for a in p.args]
    return None


def label_query(ctx, sparql, timeout=TIMEOUT):
    """(label record, None) or (None, reason)."""
    try:
        edges, tpats, other, proj = parse_patterns(sparql)
        star = select_star(sparql)
    except Exception as e:
        return None, f"parse_error: {type(e).__name__}"
    rows, err = run_with_timeout(ctx.store, star, timeout)
    if err == "timeout":
        return None, "timeout"
    if err:
        return None, "error"
    if not rows:
        return None, "empty"
    types, anc = ctx.types, ctx.anc
    YV, YE, Yans = set(), set(), set()
    cols = collections.defaultdict(set)
    tclass = collections.defaultdict(set)
    for s, c in tpats:
        if isinstance(s, Variable):
            tclass[str(s)].add(str(c))

    def val(sol, t):
        if isinstance(t, Variable):
            try:
                return sol[str(t)]
            except (KeyError, ValueError):
                return None
        return ox.NamedNode(str(t)) if isinstance(t, URIRef) else None

    # variables bound to literals are attribute tails, not part of the entity chain
    lit_vars = set()
    for sol in rows[:200]:
        for s, p, o in edges:
            if isinstance(o, Variable) and isinstance(val(sol, o), ox.Literal):
                lit_vars.add(str(o))
    ent_edges = [e for e in edges if not (isinstance(e[2], Variable) and str(e[2]) in lit_vars)]
    chain = chain_order(ent_edges)
    typed_edges = [e for e in ent_edges if isinstance(e[0], Variable) and isinstance(e[2], Variable)
                   and str(e[0]) in tclass and str(e[2]) in tclass]
    chain2 = chain_order(typed_edges) if len(typed_edges) < len(ent_edges) else None
    path_counts = collections.Counter()
    path_counts2 = collections.Counter()
    seq_other = [(s, _seq_iris(p), o) for s, p, o in other]
    for sol in rows:
        litmap = {}
        for s, p, o in edges:
            sv, ov = val(sol, s), val(sol, o)
            if isinstance(sv, ox.NamedNode):
                YV.add(sv.value)
                if isinstance(ov, ox.NamedNode):
                    YE.add((sv.value, str(p), ov.value))
                    YV.add(ov.value)
                elif isinstance(ov, ox.Literal):
                    a = attr_id(sv.value, str(p), ov.value)
                    if a in ctx.attr_ok:
                        YV.add(a)
                        YE.add((sv.value, str(p), a))
                        if isinstance(o, Variable):
                            litmap[str(o)] = a
        for s, c in tpats:
            sv = val(sol, s)
            if isinstance(sv, ox.NamedNode):
                YV.add(sv.value)
                YV.add(str(c))
                for t in types.get(sv.value, ()):
                    if str(c) in anc.get(t, {t}):
                        YE.add((sv.value, RDF_TYPE, t))
                        YV.add(t)
        for s, seq, o in seq_other:
            sv, ov = val(sol, s), val(sol, o)
            for v in (sv, ov):
                if isinstance(v, ox.NamedNode):
                    YV.add(v.value)
            if seq and isinstance(sv, ox.NamedNode) and ov is not None:
                frontier = [(sv.value, [])]
                for p_ in seq[:-1]:
                    nxt = []
                    for n, tr in frontier:
                        for m in ctx.out.get((n, p_), ()):
                            if isinstance(m, ox.NamedNode):
                                nxt.append((m.value, tr + [(n, p_, m.value)]))
                    frontier = nxt[:50]
                for n, tr in frontier:
                    hit = None
                    for m in ctx.out.get((n, seq[-1]), ()):
                        if m == ov:
                            if isinstance(m, ox.Literal):
                                a = attr_id(n, seq[-1], m.value)
                                hit = a if a in ctx.attr_ok else None
                            else:
                                hit = m.value
                            break
                    if hit:
                        for (x, p_, y) in tr + [(n, seq[-1], hit)]:
                            YE.add((x, p_, y)); YV.add(x); YV.add(y)
                        if isinstance(o, Variable) and isinstance(ov, ox.Literal):
                            litmap[str(o)] = hit
                        break
        for v in proj:
            try:
                x = sol[v]
            except (KeyError, ValueError):
                x = None
            if isinstance(x, ox.NamedNode):
                Yans.add(x.value); cols[v].add(x.value)
            elif isinstance(x, ox.Literal) and v in litmap:
                Yans.add(litmap[v]); cols[v].add(litmap[v])
        for ch, pc in ((chain, path_counts), (chain2, path_counts2)):
            if not ch:
                continue
            key, ok = [], True
            for i, (a, p, d, c) in enumerate(ch):
                if i == 0:
                    av = val(sol, Variable(a))
                    key.append(deepest_type(types.get(av.value, ()), anc) if isinstance(av, ox.NamedNode) else None)
                cv = val(sol, Variable(c))
                ct = deepest_type(types.get(cv.value, ()), anc) if isinstance(cv, ox.NamedNode) else None
                key += [p, d, ct]
                ok &= ct is not None
            if ok and key[0] is not None:
                pc[tuple(key)] += 1
    if not path_counts and path_counts2:
        chain, path_counts = chain2, path_counts2
    known_cls = {c for cs in tclass.values() for c in cs} | {t for ts in types.values() for t in ts}
    YV = {n for n in YV if n in ctx.nodes or n in known_cls or is_attr(n)}
    p_ast = [[sorted(tclass.get(str(s), [None]))[0] if isinstance(s, Variable) else str(s), str(p),
              sorted(tclass.get(str(o), [None]))[0] if isinstance(o, Variable) else str(o)]
             for s, p, o in edges]
    return {
        "n_rows": len(rows), "truncated": len(rows) >= ROW_CAP,
        "Y_V": sorted(YV), "Y_E": sorted(YE), "Y_ans": sorted(Yans),
        "Y_ans_cols": {v: sorted(cols[v]) for v in proj},
        "lit_vars": sorted(v for v in proj if v in lit_vars),
        "proj": proj, "P_ast": p_ast,
        "chain": [list(c) for c in chain] if chain else None,
        "P_inst": list(path_counts.most_common(1)[0][0]) if path_counts else None,
    }, None


def query_weight(stratum, sparql):
    """223P connection-topology queries (connection points, cnx) count half."""
    return 0.5 if (stratum == "s223" and ("cnx" in sparql or "hasConnectionPoint" in sparql)) else 1.0


# ----------------------------------------------------------------------------- Build2SPARQL buildings
def building_meta(b):
    return json.loads((paths.B2S_DIR / f"{b}.json").read_text(encoding="utf-8"))[0]


def _worker(b, skip, conn):
    try:
        ctx = Ctx(b)
        meta = building_meta(b)
        out, stats = [], {}
        for q in meta["queries"]:
            if q["query_id"] in skip:
                stats["timeout"] = stats.get("timeout", 0) + 1
                continue
            conn.send(("progress", q["query_id"]))
            rec, why = label_query(ctx, q["sparql_query"])
            if rec is None:
                k = why.split(":")[0]
                stats[k] = stats.get(k, 0) + 1
                continue
            stats["ok"] = stats.get("ok", 0) + 1
            qs = sorted(q["questions"], key=lambda x: x["question_number"])
            r = {"query_id": q["query_id"], "pattern_type": q["pattern_type"], "source": "b2s",
                 "sparql_query": q["sparql_query"], "weight": query_weight(ctx.stratum, q["sparql_query"]),
                 "questions": [x["question_text"] for x in qs], "sources": [x["source"] for x in qs]}
            r.update(rec)
            out.append(r)
        n_exec = len(out)
        if len(out) > MAX_Q:
            out = sorted(random.Random(0).sample(out, MAX_Q), key=lambda r: r["query_id"])
        conn.send(("done", {"building": b, "stratum": ctx.stratum, "split": paths.split_of(b),
                            "n_queries": len(meta["queries"]), "n_exec": n_exec, "n_kept": len(out),
                            "stats": stats, "queries": out}))
    except Exception as e:
        conn.send(("fail", f"{type(e).__name__}: {e}"))
    conn.close()


def run_building(b):
    """Label one building in a child process; a query that hangs past the timeout kills it and is skipped."""
    skip = set()
    t0 = time.time()
    while True:
        parent, child = mp.Pipe(duplex=False)
        p = mp.Process(target=_worker, args=(b, tuple(skip), child), daemon=True)
        p.start()
        child.close()
        cur, last = None, time.time()
        while True:
            if parent.poll(5):
                try:
                    kind, payload = parent.recv()
                except EOFError:
                    p.join()
                    return {"building": b, "fail": "worker died"}
                if kind == "progress":
                    cur, last = payload, time.time()
                elif kind == "done":
                    p.join()
                    payload["seconds"] = round(time.time() - t0, 1)
                    return payload
                else:
                    p.join()
                    return {"building": b, "fail": payload}
            elif cur and time.time() - last > TIMEOUT + 30:
                p.kill()
                skip.add(cur)
                print(f"  [{b}] hard timeout on {cur}; restarting", flush=True)
                break
            elif not p.is_alive() and not parent.poll(0):
                return {"building": b, "fail": "worker exited"}


def main(buildings, procs=8, force=False):
    paths.LABEL_DIR.mkdir(parents=True, exist_ok=True)
    pending = [b for b in buildings if force or not (paths.LABEL_DIR / f"{b}.json").exists()]
    with ThreadPoolExecutor(procs) as ex:
        for res in ex.map(run_building, pending):
            b = res["building"]
            if "fail" in res:
                print(f"{b}: FAIL {res['fail']}", flush=True)
                continue
            (paths.LABEL_DIR / f"{b}.json").write_text(json.dumps(res))
            print(f"{b}: {res['n_kept']}/{res['n_queries']} queries {res['stats']} {res['seconds']}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(paths.expand(a.buildings), a.procs, a.force)
