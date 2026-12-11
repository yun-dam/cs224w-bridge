"""Long-path synthetic SELECT queries (3-7 hops, literal columns) on the cleaned training graphs (train / val).

Same class-level schema, relation weights, rendering and labelling as retriever.synth, but
  * a target hop count T in [3, 7] is drawn first (hops = all non-type triple patterns, literal and
    external-reference tails included);
  * the shape is an entity chain or a two-branch star around an anchor class;
  * 1-3 attribute tails, preferably on the far ends of the branches: direct literal predicates or two hops
    through an untyped / external-reference node;
  * 2-6 projected columns mixing entity and literal columns, at least one literal column;
  * per-hop quotas, so that long queries are not crowded out by the easier short ones.
Questions: template question plus paraphrases (retriever.paraphrase); retriever.prep decides which are used.

python -m retriever.synth_long [--buildings training] [--procs 8] [--llm]
Output: runs/synth_long/<building>.json
"""
import argparse
import collections
import json
import math
import random
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

from common.rdf import LABEL
from retriever import paths
from retriever.labels import Ctx
from retriever.paraphrase import add_questions
from retriever.synth import attr_weight, pw, render, schema, signature, template_question, training_only, validate

TARGET = {"s223": 30, "brick": 15}
HOP_W = {3: 1.0, 4: 1.2, 5: 1.2, 6: 1.0, 7: 0.8}


def gen_long(rng, members, adj, attrs, hop_w, star_p=0.4):
    cands = [c for c in members if adj.get(c)]
    if not cands:
        return None

    def rich(c):
        return sum(attr_weight(a) for a in attrs.get(c, []) if a["path"][-1] != LABEL)

    wts = [math.sqrt(len(members[c])) * (1 + max((pw(p) for p, *_ in adj.get(c, [])), default=0))
           * (1 + min(rich(c), 6.0)) for c in cands]
    T = rng.choices(list(hop_w), list(hop_w.values()))[0]
    plan = [2 if rng.random() < 0.45 else 1 for _ in range(rng.choice([1, 1, 2, 2, 3]))]
    E = max(1, T - sum(plan))
    c0 = rng.choices(cands, wts)[0]
    vars_, edges = [c0], []

    def extend(start, n):
        cur = start
        for _ in range(n):
            opts = [(p, d, b, k) for p, d, b, k in adj.get(vars_[cur], []) if b not in vars_]
            if not opts:
                return cur
            p, d, b, _ = rng.choices(opts, [pw(p) * math.log(2 + k) for p, d, b, k in opts])[0]
            vars_.append(b)
            j = len(vars_) - 1
            edges.append((cur, p, j) if d == 1 else (j, p, cur))
            cur = j
        return cur

    ends = []
    star = E >= 2 and rng.random() < star_p
    if star:
        l1 = rng.randint(1, E - 1)
        ends.append(extend(0, l1))
        n0 = len(vars_)
        ends.append(extend(0, E - l1))
        if len(vars_) == n0:
            star = False
    else:
        ends.append(extend(0, E))
        ends.append(0)
    if not edges:
        return None
    owners_pref = list(dict.fromkeys(ends + list(range(len(vars_)))))
    chosen = []
    for want in plan:
        for _ in range(6):
            pool = [i for i in owners_pref if attrs.get(vars_[i])]
            if not pool:
                break
            i = rng.choices(pool, [3.0 if k in ends else 0.7 for k in pool])[0]
            taken = {(x, tuple(y["path"])) for x, y in chosen}
            opts = [a for a in attrs[vars_[i]] if (i, tuple(a["path"])) not in taken]
            if not opts:
                continue
            same = [a for a in opts if len(a["path"]) == want]
            opts = same or opts
            chosen.append((i, rng.choices(opts, [attr_weight(a) for a in opts])[0]))
            break
    if not any(a["kind"] == "lit" for _, a in chosen):
        return None
    total = len(edges) + sum(len(a["path"]) for _, a in chosen)
    if total < min(hop_w) or total > max(hop_w):
        return None
    n_cols = rng.choice([2, 3, 3, 4, 4, 5, 6])
    n_ent = max(0 if rng.random() < 0.15 else 1, min(len(vars_), n_cols - len(chosen)))
    if n_ent + len(chosen) < 2 or n_ent + len(chosen) > 6:
        return None
    pref = [e for e in dict.fromkeys(ends) if e < len(vars_)]
    rest = [i for i in range(len(vars_)) if i not in pref]
    rng.shuffle(rest)
    ent_proj = sorted((pref + rest)[:n_ent])
    return {"vars": vars_, "edges": edges, "attrs": chosen, "ent_proj": ent_proj, "branched": star}


def query_span(q):
    """Longest simple path (tree diameter) of the query graph."""
    adj = collections.defaultdict(set)
    for i, _, j in q["edges"]:
        adj[("v", i)].add(("v", j)); adj[("v", j)].add(("v", i))
    for k, (i, a) in enumerate(q["attrs"]):
        prev = ("v", i)
        for h in range(len(a["path"])):
            nxt = ("a", k, h)
            adj[prev].add(nxt); adj[nxt].add(prev)
            prev = nxt

    def far(src):
        dist, stack = {src: 0}, [src]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    stack.append(w)
        return max(dist.items(), key=lambda kv: kv[1])

    if not adj:
        return 0
    u, _ = far(next(iter(adj)))
    return far(u)[1]


def mine(ctx, target, hop_w, seed):
    """Valid queries fill per-hop quotas proportional to hop_w; the rest are held in reserve and fill up the
    target at the end, longest first."""
    members, adj, attrs = schema(ctx)
    rng = random.Random(seed)
    seen, out, stats = set(), [], collections.Counter()
    wsum = sum(hop_w.values())
    quota = {h: math.ceil(target * w / wsum) for h, w in hop_w.items()}
    reserve = []
    for _ in range(200 * target):
        if len(out) >= target:
            break
        q = gen_long(rng, members, adj, attrs, hop_w)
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
        n_hops = len(q["edges"]) + sum(len(a["path"]) for _, a in q["attrs"])
        dest = out if sum(x["n_hops"] == n_hops for x in out) < quota.get(n_hops, 0) else reserve
        stats["ok" if dest is out else "ok_reserve"] += 1
        dest.append({"query_id": "", "signature": sig, "source": "synth_long",
                     "pattern_type": "synth_long_star" if q["branched"] else "synth_long_chain",
                     "sparql_query": sparql, "roles": roles, "n_distinct_rows": len(rows),
                     "has_literal_proj": any(r["kind"] == "lit" for r in roles),
                     "n_lit_cols": sum(r["kind"] == "lit" for r in roles), "n_cols": len(roles),
                     "n_hops": n_hops, "n_entity_hops": len(q["edges"]), "span": query_span(q),
                     "template": template_question(q, names, roles), "weight": 1.0, **rec})
    rng.shuffle(reserve)
    reserve.sort(key=lambda x: -x["n_hops"])
    out += reserve[: max(0, target - len(out))]
    for k, x in enumerate(out, 1):
        x["query_id"] = f"SYNL_{k:03d}"
    return out, stats


def mine_building(b):
    t0 = time.time()
    ctx = Ctx(b)
    out, stats = mine(ctx, TARGET[ctx.stratum], HOP_W, zlib.crc32(("long:" + b).encode()))
    return {"building": b, "stratum": ctx.stratum, "split": paths.split_of(b), "stats": dict(stats),
            "seconds": round(time.time() - t0, 1), "queries": out}


def _job(b):
    try:
        return mine_building(b)
    except Exception as e:
        return {"building": b, "fail": f"{type(e).__name__}: {e}"}


def main(buildings, procs=8, force=False, llm=False):
    paths.SYNTH_LONG_DIR.mkdir(parents=True, exist_ok=True)
    pending = [b for b in buildings if force or not (paths.SYNTH_LONG_DIR / f"{b}.json").exists()]
    results = []
    with ProcessPoolExecutor(procs) as ex:
        futs = {ex.submit(_job, b): b for b in pending}
        for f in as_completed(futs):
            r = f.result()
            if "fail" in r:
                print(f"{r['building']}: FAIL {r['fail']}", flush=True)
                continue
            results.append(r)
            print(f"{r['building']} [{r['stratum']}/{r['split']}]: {len(r['queries'])} {r['stats']} "
                  f"{r['seconds']}s", flush=True)
    add_questions(results, "synth_long", llm)
    for r in results:
        (paths.SYNTH_LONG_DIR / f"{r['building']}.json").write_text(json.dumps(r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--llm", action="store_true", help="paraphrase queries missing from the paraphrase file")
    a = ap.parse_args()
    main(training_only(paths.expand(a.buildings)), a.procs, a.force, a.llm)
