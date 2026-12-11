"""Synthetic multi-column SELECT queries on the training buildings (train and val split only).

A class-level schema of each building (primary types, deepest rule) is sampled by random walks of 0-4 hops
(223P semantic relations and Brick relations up-weighted, 223P connection topology down-weighted), with an
optional second branch from the anchor, plus 1-3 attributes of path entities: a literal (rdfs:label,
timeseries id, BACnet object name, ...), an untyped IRI value (unit, quantity kind, ...) or one hop through an
untyped or external-reference node. 3-6 projected columns. Queries are generated and validated on the source
graph (1-2000 DISTINCT rows, every column mapped to graph nodes), deduplicated by a class-level signature and
labelled on the cleaned graph (retriever.labels.label_query).

Questions: the template question plus two paraphrases (technical / plain wording) from
retriever/data/paraphrases.jsonl.gz; queries without one there can be paraphrased with --llm (retriever.paraphrase).

python -m retriever.synth [--buildings training] [--procs 8] [--llm]
Output: runs/synth/<building>.json
"""
import argparse
import collections
import hashlib
import json
import math
import random
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyoxigraph as ox

from common.rdf import LABEL, OWL, RDF_TYPE, SUBCLASS, local_name, run_with_timeout
from retriever import paths
from retriever.graph import attr_id, split_name
from retriever.labels import Ctx, label_query
from retriever.paraphrase import add_questions

MAX_ROWS = 2000
QTIMEOUT = 20
TARGET = {"s223": 35, "brick": 10}
PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "brick": "https://brickschema.org/schema/Brick#",
    "ref": "https://brickschema.org/schema/Brick/ref#",
    "s223": "http://data.ashrae.org/standard223#",
    "qudt": "http://qudt.org/schema/qudt/",
    "bacnet": "http://data.ashrae.org/bacnet/2020#",
    "bgm": "https://buildgraph.org/meta#",
}
PRIO = {"hasDomainSpace": 4, "contains": 3, "hasProperty": 4, "hasExternalReference": 4, "observes": 4,
        "hasObservationLocation": 4, "hasPhysicalLocation": 3, "hasDomain": 2, "encloses": 3, "mapsTo": 2,
        "actuates": 3, "actuatedByProperty": 3, "hasRole": 1, "connectedTo": 2, "connectedFrom": 2,
        "hasPoint": 3, "isPointOf": 3, "feeds": 3, "isFedBy": 3, "hasLocation": 3, "isLocationOf": 3,
        "hasPart": 3, "isPartOf": 3, "controls": 2, "hasUnit": 3, "hasQuantityKind": 3}
TOPO = {"cnx", "hasConnectionPoint", "isConnectionPointOf", "connectsAt", "connectsThrough",
        "connectedThrough", "connected", "connectsFrom", "connectsTo", "hasMedium"}
SKIP_P = {RDF_TYPE, SUBCLASS}


def pw(p):
    ln = local_name(p)
    return 0.15 if ln in TOPO else PRIO.get(ln, 1.0)


def qname(iri):
    for k, ns in PREFIXES.items():
        if iri.startswith(ns) and re.fullmatch(r"[A-Za-z_][\w\-]*", iri[len(ns):]):
            return f"{k}:{iri[len(ns):]}"
    return f"<{iri}>"


def camel(s):
    w = re.sub(r"[^0-9A-Za-z]+", " ", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)).split()
    if not w:
        return "x"
    out = w[0].lower() + "".join(x[:1].upper() + x[1:].lower() for x in w[1:])
    return out if out[0].isalpha() else "v" + out


def attr_word(path):
    ln = local_name(path[-1])
    ln = re.sub(r"^has(?=[A-Z])", "", ln)
    return split_name(ln)


# ----------------------------------------------------------------------------- class-level schema
def schema(ctx):
    """(class -> member nodes, class adjacency [(pred, dir, class, count)], class -> attribute paths)."""
    prim = {s: c for s, c in ctx.prim.items() if c and not c.startswith(OWL)}
    members = collections.defaultdict(list)
    for s, c in prim.items():
        members[c].append(s)
    steps = collections.Counter()
    out_by = collections.defaultdict(list)
    for t in ctx.abox:
        s, p, o = t.subject.value, t.predicate.value, t.object
        if p in SKIP_P or p.startswith(OWL) or s.startswith(OWL):
            continue
        out_by[s].append((p, o))
        if isinstance(o, ox.NamedNode) and s in prim and o.value in prim:
            steps[(prim[s], p, prim[o.value])] += 1
    adj = collections.defaultdict(list)
    for (a, p, b), n in steps.items():
        if a != b:
            adj[a].append((p, 1, b, n))
            adj[b].append((p, -1, a, n))
    attrs = {}
    for c, ms in members.items():
        cnt = collections.Counter()
        kinds = {}
        for s in ms:
            seen = set()
            for p, o in out_by.get(s, ()):
                if isinstance(o, ox.Literal):
                    if attr_id(s, p, o.value) in ctx.attr_ok:
                        seen.add(((p,), "lit"))
                elif isinstance(o, ox.NamedNode) and (o.value not in prim or "ExternalReference" in p):
                    m = o.value
                    if not m.startswith("urn:bnode:") and m not in ctx.types:
                        seen.add(((p,), "iri"))
                    via = m not in ctx.types or "ExternalReference" in p
                    if via:
                        for p2, o2 in out_by.get(m, ()):
                            if isinstance(o2, ox.Literal):
                                if attr_id(m, p2, o2.value) in ctx.attr_ok:
                                    seen.add(((p, p2), "lit"))
                            elif (isinstance(o2, ox.NamedNode) and not o2.value.startswith("urn:bnode:")
                                  and o2.value not in ctx.types and o2.value not in prim):
                                seen.add(((p, p2), "iri"))
            for k in sorted(seen):
                cnt[k[0]] += 1
                kinds[k[0]] = k[1]
        attrs[c] = [{"path": k, "kind": kinds[k], "cov": n / len(ms)} for k, n in cnt.items()]
    return members, adj, attrs


def attr_weight(a):
    ln = local_name(a["path"][-1])
    w = 0.6 if a["path"][-1] == LABEL else 1.5
    if ln in ("hasTimeseriesId", "hasUnit", "hasQuantityKind", "object-name", "object-identifier",
              "device-identifier", "hasValue", "storedAt", "hasExternalReference", "description") \
            or len(a["path"]) == 2:
        w = 3.0
    if ln in ("hasMedium", "hasRole", "hasEnumerationKind", "ofMedium", "hasAspect"):
        w = 0.8
    return w * (0.3 + a["cov"])


# ----------------------------------------------------------------------------- generation
def gen_query(rng, members, adj, attrs):
    cands = [c for c in members if adj.get(c) or attrs.get(c)]
    if not cands:
        return None

    def rich(c):
        return sum(attr_weight(a) for a in attrs.get(c, []) if a["path"][-1] != LABEL)

    wts = [math.sqrt(len(members[c])) * (1 + max((pw(p) for p, *_ in adj.get(c, [])), default=0))
           * (1 + min(rich(c), 6.0)) for c in cands]
    c0 = rng.choices(cands, wts)[0]
    vars_ = [c0]
    edges = []
    L = rng.choice([0, 1, 1, 2, 2, 3, 3, 4])

    def extend(start, n):
        cur = start
        for _ in range(n):
            opts = [(p, d, b, k) for p, d, b, k in adj.get(vars_[cur], []) if b not in vars_]
            if not opts:
                return
            p, d, b, _ = rng.choices(opts, [pw(p) * math.log(2 + k) for p, d, b, k in opts])[0]
            vars_.append(b)
            j = len(vars_) - 1
            edges.append((cur, p, j) if d == 1 else (j, p, cur))
            cur = j

    branched = False
    if rng.random() < 0.35:
        l1 = rng.choice([1, 2])
        extend(0, l1)
        n0 = len(vars_)
        anchor = 1 if (len(vars_) == 3 and rng.random() < 0.5) else 0
        if n0 >= 2:
            extend(anchor, rng.choice([1, 1, 2]))
        branched = len(vars_) > n0
    else:
        extend(0, L)
    n_attr = rng.choice([1, 1, 2, 2, 3])
    owners = [i for i, c in enumerate(vars_) if attrs.get(c)]
    chosen = []
    for _ in range(n_attr * 3):
        if len(chosen) >= n_attr or not owners:
            break
        i = rng.choices(owners, [0.5 + min(rich(vars_[o]), 6.0) for o in owners])[0]
        opts = [a for a in attrs[vars_[i]] if (i, a["path"]) not in {(x, y["path"]) for x, y in chosen}]
        if not opts:
            continue
        chosen.append((i, rng.choices(opts, [attr_weight(a) for a in opts])[0]))
    n_ent = len(vars_)
    if not chosen and n_ent < 3:
        return None
    arity = rng.choice([3, 3, 4, 4, 5, 6])
    n_ent_proj = max(1, min(n_ent, arity - len(chosen)))
    if n_ent_proj + len(chosen) < 3:
        return None
    ent_proj = sorted(rng.sample(range(n_ent), n_ent_proj))
    return {"vars": vars_, "edges": edges, "attrs": chosen, "ent_proj": ent_proj, "branched": branched}


def signature(q):
    v = q["vars"]
    e = sorted((v[i], p, v[j]) for i, p, j in q["edges"])
    a = sorted((v[i], a["path"]) for i, a in q["attrs"])
    pr = sorted(v[i] for i in q["ent_proj"])
    return hashlib.sha1(json.dumps([e, a, pr], sort_keys=True).encode()).hexdigest()[:16]


def render(q):
    vars_ = q["vars"]
    names, used = [], collections.Counter()
    for c in vars_:
        n = camel(local_name(c))
        used[n] += 1
        names.append(n if used[n] == 1 else f"{n}{used[n]}")
    body, proj, roles = [], [], []
    for i, c in enumerate(vars_):
        body.append(f"    ?{names[i]} rdf:type {qname(c)} .")
    for i, p, j in q["edges"]:
        body.append(f"    ?{names[i]} {qname(p)} ?{names[j]} .")
    attr_vars = []
    taken = set(names)
    for i, a in q["attrs"]:
        base = names[i] + "".join(w.capitalize() for w in attr_word(a["path"]).split()) or names[i] + "Value"
        av = base
        k = 2
        while av in taken:
            av, k = f"{base}{k}", k + 1
        taken.add(av)
        if len(a["path"]) == 1:
            body.append(f"    ?{names[i]} {qname(a['path'][0])} ?{av} .")
        else:
            mid = av + "Node"
            taken.add(mid)
            body.append(f"    ?{names[i]} {qname(a['path'][0])} ?{mid} .")
            body.append(f"    ?{mid} {qname(a['path'][1])} ?{av} .")
        attr_vars.append((av, i, a))
    for i in q["ent_proj"]:
        proj.append(names[i])
        roles.append({"var": names[i], "kind": "entity", "class": vars_[i]})
    for av, i, a in attr_vars:
        proj.append(av)
        roles.append({"var": av, "kind": a["kind"], "owner": names[i], "owner_class": vars_[i],
                      "path": list(a["path"])})
    btxt = "\n".join(body)
    pre = "\n".join(f"PREFIX {k}: <{v}>" for k, v in PREFIXES.items() if re.search(rf"(?<![\w?]){k}:", btxt))
    sparql = f"{pre}\n\nSELECT DISTINCT {' '.join('?' + x for x in proj)} WHERE {{\n" + "\n".join(body) + "\n}"
    return sparql, names, roles


def template_question(q, names, roles):
    vars_ = q["vars"]
    cn = [split_name(local_name(c)) for c in vars_]
    clauses = []
    for i, p, j in q["edges"]:
        clauses.append(f"a {cn[i]} {split_name(local_name(p))} a {cn[j]}")
    descs = []
    for r in roles:
        if r["kind"] == "entity":
            descs.append(f"the {split_name(local_name(r['class']))}")
        else:
            descs.append(f"the {attr_word(r['path'])} of the {split_name(local_name(r['owner_class']))}")
    lst = ", ".join(descs[:-1]) + f" and {descs[-1]}" if len(descs) > 1 else descs[0]
    if clauses:
        return f"Where {' and '.join(clauses)}, list {lst}."
    return f"For each {cn[0]}, list {lst}."


def validate(ctx, sparql, roles, stats):
    """Label record of a generated query if it returns 1..MAX_ROWS rows and maps every column, else None."""
    rows, err = run_with_timeout(ctx.store, sparql + f" LIMIT {MAX_ROWS + 1}", QTIMEOUT)
    if err or not rows or len(rows) > MAX_ROWS:
        stats["err" if err else ("empty" if not rows else "too_many")] += 1
        return None, rows
    rec, why = label_query(ctx, sparql, QTIMEOUT)
    if rec is None or not rec["Y_ans"]:
        stats["label_" + (why or "noans")] += 1
        return None, rows
    if any(not rec["Y_ans_cols"].get(r["var"]) for r in roles):
        stats["col_unmapped"] += 1
        return None, rows
    return rec, rows


def mine_building(b):
    t0 = time.time()
    ctx = Ctx(b, nt=paths.raw_nt(b))
    target = TARGET[ctx.stratum]
    members, adj, attrs = schema(ctx)
    rng = random.Random(zlib.crc32(b.encode()))
    seen, out, stats = set(), [], collections.Counter()
    for _ in range(40 * target):
        if len(out) >= target:
            break
        q = gen_query(rng, members, adj, attrs)
        if q is None:
            stats["gen_none"] += 1
            continue
        sig = signature(q)
        if sig in seen:
            stats["dup"] += 1
            continue
        seen.add(sig)
        sparql, names, roles = render(q)
        rec, rows = validate(ctx, sparql, roles, stats)
        if rec is None:
            continue
        stats["ok"] += 1
        out.append({"query_id": f"SYN_{len(out) + 1:03d}", "signature": sig, "source": "synth",
                    "pattern_type": "synth_branch" if q["branched"] else ("synth_chain" if q["edges"] else "synth_attr"),
                    "sparql_query": sparql, "roles": roles, "n_distinct_rows": len(rows),
                    "has_literal_proj": any(r["kind"] == "lit" for r in roles), "n_hops": len(q["edges"]),
                    "template": template_question(q, names, roles), "weight": 1.0, **rec})
    # final labels on the cleaned graph
    clean = Ctx(b)
    kept = []
    for q in out:
        rec, _ = label_query(clean, q["sparql_query"], 30)
        if rec is None or not rec["Y_ans"]:
            stats["dropped_on_clean_graph"] += 1
            continue
        kept.append({**{k: v for k, v in q.items() if k not in rec}, **rec})
    return {"building": b, "stratum": ctx.stratum, "split": paths.split_of(b), "n_classes": len(members),
            "stats": dict(stats), "seconds": round(time.time() - t0, 1), "queries": kept}


def _job(b):
    try:
        return mine_building(b)
    except Exception as e:
        return {"building": b, "fail": f"{type(e).__name__}: {e}"}


def main(buildings, procs=8, force=False, llm=False):
    paths.SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    pending = [b for b in buildings if force or not (paths.SYNTH_DIR / f"{b}.json").exists()]
    results = []
    with ProcessPoolExecutor(procs) as ex:
        futs = {ex.submit(_job, b): b for b in pending}
        for f in as_completed(futs):
            r = f.result()
            if "fail" in r:
                print(f"{r['building']}: FAIL {r['fail']}", flush=True)
                continue
            results.append(r)
            print(f"{r['building']} [{r['stratum']}/{r['split']}]: {len(r['queries'])} queries {r['stats']} "
                  f"{r['seconds']}s", flush=True)
    add_questions(results, "synth", llm)
    for r in results:
        (paths.SYNTH_DIR / f"{r['building']}.json").write_text(json.dumps(r))


def training_only(buildings):
    allowed = set(paths.training_buildings())
    bad = [b for b in buildings if b not in allowed]
    assert not bad, f"synthetic queries are generated for train/val buildings only: {bad}"
    return buildings


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--llm", action="store_true", help="paraphrase queries missing from the paraphrase file")
    a = ap.parse_args()
    main(training_only(paths.expand(a.buildings)), a.procs, a.force, a.llm)
