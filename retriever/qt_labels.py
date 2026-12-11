"""Action-sequence labels for the query-template decoder from the labelled queries of a building.

Every Build2SPARQL and synthetic query of a train / val building (all question phrasings) is parsed into its
UNION branches (property paths expanded, at most 6 branches); the variables get schema tokens from the classes
of their bindings (primary types, specific rule; literals, named values and untyped nodes), and each branch is
turned into the canonical action sequence: anchor at a projected class variable, breadth-first EXTEND /
CONSTRAIN in predicate order, then PROJECT and STOP. Branches share the query weight.

python -m retriever.qt_labels [--buildings training] [--procs 8] [--force]
Output: runs/qt/labels/<building>.json
"""
import argparse
import collections
import itertools
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyoxigraph as ox
import torch
from rdflib import Literal, URIRef, Variable
from rdflib.paths import AlternativePath, InvPath, MulPath, SequencePath
from rdflib.plugins.sparql import prepareQuery
from rdflib.plugins.sparql.parserutils import CompValue

from common.rdf import RDF_TYPE, run_with_timeout
from retriever import paths
from retriever import qt_graph as Q
from retriever.labels import Ctx, select_star
from retriever.prep import records
from retriever.qt_schema import untyped_key

ROWS = 500
MAX_BRANCHES = 6


class Unsupported(Exception):
    pass


def _branches(node):
    if isinstance(node, CompValue):
        if node.name == "BGP":
            return [list(node.triples)]
        if node.name == "Union":
            return _branches(node.p1) + _branches(node.p2)
        if node.name == "Minus":
            return _branches(node.p1)
        kids = [_branches(v) for v in node.values() if isinstance(v, (CompValue, list))]
        kids = [k for k in kids if k != [[]]]
        if not kids:
            return [[]]
        out = [[]]
        for k in kids:
            out = [a + b for a in out for b in k]
        return out
    if isinstance(node, list):
        out = [[]]
        for v in node:
            k = _branches(v)
            if k != [[]]:
                out = [a + b for a in out for b in k]
        return out
    return [[]]


def _expand(s, p, o, fresh):
    if isinstance(p, URIRef):
        return [[(s, p, o)]]
    if isinstance(p, InvPath):
        return _expand(o, p.arg, s, fresh)
    if isinstance(p, SequencePath):
        mids = [Variable(f"_pp{next(fresh)}") for _ in range(len(p.args) - 1)]
        nodes = [s] + mids + [o]
        alts = [[]]
        for i, a in enumerate(p.args):
            e = _expand(nodes[i], a, nodes[i + 1], fresh)
            alts = [x + y for x in alts for y in e]
        return alts
    if isinstance(p, AlternativePath):
        return [alt for a in p.args for alt in _expand(s, a, o, fresh)]
    raise Unsupported(type(p).__name__)


def parse_query(sparql):
    q = prepareQuery(sparql)
    fresh = itertools.count()
    tpat = collections.defaultdict(list)
    out = []
    for br in _branches(q.algebra):
        alts = [[]]
        for s, p, o in br:
            if isinstance(p, URIRef) and str(p) == RDF_TYPE and isinstance(o, URIRef):
                if isinstance(s, Variable):
                    tpat[str(s)].append(str(o))
                continue
            if (isinstance(p, SequencePath) and len(p.args) == 2 and str(p.args[0]) == RDF_TYPE
                    and isinstance(p.args[1], MulPath)):
                if isinstance(s, Variable) and isinstance(o, URIRef):
                    tpat[str(s)].append(str(o))
                continue
            if isinstance(p, Variable):
                raise Unsupported("variable predicate")
            e = _expand(s, p, o, fresh)
            alts = [x + y for x in alts for y in e]
            if len(alts) > MAX_BRANCHES:
                raise Unsupported("too many branches")
        out += [a for a in alts if a]
    if len(out) > MAX_BRANCHES:
        raise Unsupported("too many branches")
    proj = q.algebra.get("PV") or []
    proj = [str(v) for v in proj]
    return out, tpat, proj


def _cls_of(ctx, v):
    if v is None:
        return None
    if isinstance(v, ox.Literal):
        return "LIT"
    if isinstance(v, ox.NamedNode):
        c = ctx.prim.get(v.value)
        if c:
            return c
        if not hasattr(ctx, "_subjects"):
            ctx._subjects = {s for s, _ in ctx.out}
        return "UNTYPED" if v.value in ctx._subjects else "VALUE"
    return None


def var_classes(ctx, rows, triples):
    cnt = collections.defaultdict(collections.Counter)
    pairs = collections.defaultdict(collections.Counter)
    for sol in rows[:ROWS]:
        for k, (s, p, o) in enumerate(triples):
            cs = co = None
            for t in (s, o):
                if not isinstance(t, Variable):
                    continue
                try:
                    v = sol[str(t)]
                except (KeyError, ValueError):
                    v = None
                c = _cls_of(ctx, v)
                if c is None:
                    continue
                cnt[str(t)][c] += 1
                if t is s:
                    cs = c
                else:
                    co = c
            if cs or co:
                pairs[k][(cs, co)] += 1
    return {v: c.most_common(1)[0][0] for v, c in cnt.items() if c}, pairs


def canonical_actions(sc, vcls, triples, proj_vars, lit_vars, pairs=None):
    names = []
    for s, p, o in triples:
        for t in (s, o):
            if isinstance(t, Variable) and str(t) not in names:
                names.append(str(t))
    ent = [n for n in names if vcls.get(n) not in (None, "LIT")]
    if not ent:
        raise Unsupported("no entity variable")
    deg = collections.Counter()
    for s, p, o in triples:
        if isinstance(s, Variable) and isinstance(o, Variable):
            deg[str(s)] += 1; deg[str(o)] += 1
    roots = [n for n in ent if vcls[n] != "UNTYPED" and vcls[n] in sc.idx and sc.kind[sc.idx[vcls[n]]] == Q.K_CLASS]
    if not roots:
        raise Unsupported("no class root")
    root = sorted(roots, key=lambda n: (-(n in proj_vars), -deg[n], names.index(n)))[0]
    tok = {}
    actions = [(Q.ANCHOR, -1, sc.idx[vcls[root]])]
    vid = {root: 0}
    tok[root] = sc.idx[vcls[root]]
    used = [False] * len(triples)
    queue = collections.deque([root])
    lit_proj = []
    while queue:
        v = queue.popleft()
        inc = []
        for k, (s, p, o) in enumerate(triples):
            if used[k]:
                continue
            if isinstance(s, Variable) and str(s) == v:
                inc.append((k, str(p), o, False))
            elif isinstance(o, Variable) and str(o) == v:
                inc.append((k, str(p), s, True))
        inc.sort(key=lambda x: (x[1], str(x[2])))
        for k, p, other, from_obj in inc:
            if p not in sc.idx:
                raise Unsupported("unknown predicate")
            pt = sc.idx[p]
            a = tok[v]
            if isinstance(other, Literal):
                used[k] = True
                lit_proj.append((v, pt, sc.lit))
                continue
            if isinstance(other, URIRef):
                used[k] = True
                if from_obj:
                    raise Unsupported("constant subject")
                x = sc.idx.get(str(other))
                if x is not None and sc.kind[x] == Q.K_VALUE:
                    m = sc.step_id.get((a, pt, x, 0))
                    if m is None:
                        raise Unsupported("missing value step")
                    actions.append((Q.CONSTRAIN, vid[v], m))
                continue
            on = str(other)
            oc = vcls.get(on)
            if oc == "LIT" or (oc is None and on in lit_vars):
                used[k] = True
                if from_obj:
                    raise Unsupported("literal subject")
                lit_proj.append((v, pt, sc.lit))
                continue
            if oc == "VALUE":
                used[k] = True
                if from_obj:
                    raise Unsupported("value subject")
                if on in proj_vars:
                    lit_proj.append((v, pt, sc.iri_tok))
                continue
            if on in vid:
                raise Unsupported("cycle")
            if oc is None or oc == "UNTYPED":
                if from_obj:
                    raise Unsupported("untyped subject")
                b = sc.idx.get(untyped_key(sc.iri[a], p))
                if b is None:
                    cands = [m for m in sc.by_src.get(a, []) if sc.pred[m] == pt and not sc.inv[m]
                             and sc.kind[sc.dst[m]] in (Q.K_CLASS, Q.K_UNTYPED)]
                    if not cands:
                        raise Unsupported("missing step")
                    m = max(cands, key=lambda m: float(sc.s["step_logcnt"][m]))
                    b = sc.dst[m]
            else:
                b = sc.idx.get(oc)
            m = None
            if b is not None:
                m = sc.step_id.get((b, pt, a, 1)) if from_obj else sc.step_id.get((a, pt, b, 0))
            if m is None and pairs is not None and pairs.get(k):
                opts = collections.Counter()
                for (cs, co), n in pairs[k].items():
                    partner = cs if from_obj else co
                    mine = co if from_obj else cs
                    if mine == sc.iri[a] and partner and partner not in ("LIT", "UNTYPED") and partner in sc.idx:
                        opts[sc.idx[partner]] += n
                for b2, _ in opts.most_common():
                    m = sc.step_id.get((b2, pt, a, 1)) if from_obj else sc.step_id.get((a, pt, b2, 0))
                    if m is not None:
                        b = b2
                        break
            if m is None:
                cands = [x for x in sc.by_src.get(a, []) if sc.pred[x] == pt and sc.inv[x] == (1 if from_obj else 0)
                         and sc.kind[sc.dst[x]] in (Q.K_CLASS, Q.K_UNTYPED)]
                if cands:
                    m = max(cands, key=lambda x: float(sc.s["step_logcnt"][x]))
                    b = sc.dst[m]
            if m is None:
                raise Unsupported("missing step")
            used[k] = True
            actions.append((Q.EXTEND, vid[v], m))
            vid[on] = len(vid)
            tok[on] = b
            queue.append(on)
    if not all(used):
        raise Unsupported("disconnected")
    seen = set()
    for pv in proj_vars:
        if pv in vid and vcls.get(pv) not in ("LIT", "VALUE") and (vid[pv], -1) not in seen:
            actions.append((Q.PROJECT, vid[pv], -1)); seen.add((vid[pv], -1))
    for ov, pt, tgt in lit_proj:
        m = sc.step_id.get((tok[ov], pt, tgt, 0))
        if m is None:
            raise Unsupported("missing literal step")
        if (vid[ov], m) not in seen:
            actions.append((Q.PROJECT, vid[ov], m)); seen.add((vid[ov], m))
    if not any(a[0] == Q.PROJECT for a in actions):
        actions.append((Q.PROJECT, 0, -1))
    actions.append((Q.STOP, -1, -1))
    return actions


def label_building(b):
    ctx = Ctx(b, typing="specific")
    sc = Q.Schema(torch.load(paths.qt_schema_path(b), weights_only=False))
    out, stats = [], collections.Counter()
    for r in records(b):
        try:
            branches, tpat, proj = parse_query(r["sparql_query"])
        except Unsupported as e:
            stats["unsupported:" + str(e)] += 1
            continue
        except Exception:
            stats["parse_error"] += 1
            continue
        rows, err = run_with_timeout(ctx.store, select_star(r["sparql_query"]), 60)
        if err or not rows:
            stats["exec_" + (err or "empty")] += 1
            continue
        lit_vars = set(r.get("lit_vars") or [])
        proj_vars = r.get("proj") or proj
        n_ok = 0
        for bi, triples in enumerate(branches):
            vcls, pairs = var_classes(ctx, rows, triples)
            try:
                actions = canonical_actions(sc, vcls, triples, proj_vars, lit_vars, pairs)
            except Unsupported as e:
                stats["drop:" + str(e)] += 1
                continue
            st = Q.replay(sc, actions)
            out.append({"qid": r["query_id"], "branch": bi, "n_branches": len(branches), "source": r["source"],
                        "weight": r.get("weight", 1.0) / len(branches), "questions": r["questions"],
                        "actions": [list(a) for a in actions], "n_vars": len(st.var_cls),
                        "n_hops": len(st.triples), "sig": str(st.signature(sc))})
            n_ok += 1
        stats["ok" if n_ok else "dropped"] += 1
        stats["samples"] += n_ok
    return {"building": b, "split": paths.split_of(b), "stratum": paths.stratum(b), "stats": dict(stats),
            "samples": out}


def _job(b):
    t0 = time.time()
    res = label_building(b)
    res["seconds"] = round(time.time() - t0, 1)
    paths.QT_LABEL_DIR.mkdir(parents=True, exist_ok=True)
    (paths.QT_LABEL_DIR / f"{b}.json").write_text(json.dumps(res), encoding="utf-8")
    return b, res["stats"], res["seconds"]


def main(buildings, procs=8, force=False):
    pending = [b for b in buildings if paths.qt_schema_path(b).exists()
            and (force or not (paths.QT_LABEL_DIR / f"{b}.json").exists())]
    print(f"{len(pending)} buildings, {procs} procs", flush=True)
    tot = collections.Counter()
    with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_job, b): b for b in pending}
        for f in as_completed(futs):
            try:
                b, st, sec = f.result()
            except Exception as e:
                print(f"FAIL {futs[f]}: {type(e).__name__}: {e}", flush=True)
                continue
            tot.update(st)
            print(f"{b}: {sec}s {st}", flush=True)
    print("total", dict(sorted(tot.items())), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(paths.expand(a.buildings), a.procs, a.force)
