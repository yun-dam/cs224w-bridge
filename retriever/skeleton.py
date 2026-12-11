"""Whole-building schema skeleton (the E5 context, and the first part of E9).

Class-level summary of the graph: primary classes with their relations, target classes (or the named values of
untyped targets) and edge counts, plus the literal predicates per class.
  relation_skeleton  (Brick)  relations ordered by edge count, then literal predicates per class; 3500 tokens.
  coverage_skeleton  (223P)   one line per class (most instances first) so that every class and relation of
                              the graph fits the budget; 5500 tokens.
"""
import collections

from common.rdf import RDF_TYPE, SUBCLASS
from retriever.retrieve import n_tokens

BRICK_BUDGET = 3500
S223_BUDGET = 5500


def _class_edges(ig):
    g = ig.g
    ei, et = g["edge_index"], g["edge_type"]
    pt = g["primary_type"]
    rels = g["rel_names"]
    skip = {RDF_TYPE, SUBCLASS}
    edges = collections.Counter()
    untyped_vals = collections.defaultdict(collections.Counter)
    parent = {}
    for e in range(g["n_fwd_edges"]):
        r = int(et[e])
        if rels[r] in skip:
            continue
        s, o = int(ei[0, e]), int(ei[1, e])
        a, b = int(pt[s]), int(pt[o])
        if a >= 0:
            edges[(a, r, b)] += 1
            if b < 0:
                parent.setdefault(o, (a, r))
                untyped_vals[(a, r)][o] += 1
    return edges, untyped_vals, parent


def _untyped_target(ig, vals):
    named = [ig.node_str(o) for o, _ in vals.most_common(6) if not ig.g["node_ids"][o].startswith("urn:bnode:")]
    return ("{" + ", ".join(named) + (", ..." if len(vals) > 6 else "") + "}") if named else "untyped node"


def relation_skeleton(ig, budget=BRICK_BUDGET):
    g = ig.g
    pt = g["primary_type"]
    edges, untyped_vals, parent = _class_edges(ig)
    idx = {n: i for i, n in enumerate(g["node_ids"])}
    attrs = collections.defaultdict(collections.Counter)
    for iri, pairs in ig.lits.items():
        i = idx.get(iri)
        if i is None:
            continue
        c = int(pt[i])
        key = ig.cls_str(c) if c >= 0 else (
            f"[{ig.cls_str(parent[i][0])} --{ig.rel_str(parent[i][1])}--> untyped node]" if i in parent else None)
        if key is None:
            continue
        for p, _ in pairs:
            attrs[key][ig.pfx.c(p)] += 1
    head = "## Whole-building schema skeleton (class-level, all relations with instance counts)\n"
    out, used = [head], n_tokens(head)
    for (a, r, b), n in edges.most_common():
        tgt = ig.cls_str(b) if b >= 0 else _untyped_target(ig, untyped_vals[(a, r)])
        line = f"{ig.cls_str(a)} --{ig.rel_str(r)}--> {tgt}  ({n})"
        if used + n_tokens(line) > 0.65 * budget:
            out.append("... (more relations omitted)")
            break
        out.append(line)
        used += n_tokens(line)
    out.append("Literal attributes by class (predicate: count):")
    for key, cnt in sorted(attrs.items(), key=lambda kv: -sum(kv[1].values())):
        line = f"{key}: " + ", ".join(f"{p} ({n})" for p, n in cnt.most_common(8))
        if used + n_tokens(line) > budget:
            out.append("... (more classes omitted)")
            break
        out.append(line)
        used += n_tokens(line)
    return "\n".join(out)


def coverage_skeleton(ig, budget=S223_BUDGET, per_class=5):
    g = ig.g
    ei, et = g["edge_index"], g["edge_type"]
    E = g["n_fwd_edges"]
    pt = g["primary_type"]
    rels = g["rel_names"]
    edges, untyped_vals, parent = _class_edges(ig)
    n_inst = collections.Counter(int(c) for c in pt.tolist() if c >= 0)
    idx = {n: i for i, n in enumerate(g["node_ids"])}
    attrs = collections.defaultdict(collections.Counter)
    uattrs = collections.defaultdict(collections.Counter)
    for iri, pairs in ig.lits.items():
        i = idx.get(iri)
        if i is None:
            continue
        c = int(pt[i])
        if c >= 0:
            for p, _ in pairs:
                attrs[c][ig.pfx.c(p)] += 1
        elif i in parent:
            for p, _ in pairs:
                uattrs[parent[i]][ig.pfx.c(p)] += 1

    def tgt(a, r, b):
        return ig.cls_str(b) if b >= 0 else _untyped_target(ig, untyped_vals[(a, r)])

    by_cls = collections.defaultdict(list)
    for (a, r, b), n in edges.items():
        by_cls[a].append(((r, b), n))
    classes = sorted(set(by_cls) | set(attrs), key=lambda c: (-n_inst.get(c, 0), ig.cls_str(c)))
    cotype = collections.defaultdict(collections.Counter)
    tid = {i for i, n in enumerate(rels) if n == RDF_TYPE}
    for e in range(E):
        if int(et[e]) in tid:
            i, k = int(ei[0, e]), int(ei[1, e])
            c = int(pt[i])
            if c >= 0 and k != c:
                cotype[c][k] += 1
    head = ("## Whole-building schema skeleton (class-level; every class and relation of this graph appears)\n"
            "Format: Class (instances): predicate -> Target (edge count) | ... ; literals: predicate (count)\n")
    used = n_tokens(head)
    prefix, chosen, litpart = {}, {}, {}
    for c in classes:
        also = ""
        if cotype.get(c):
            k, nk = cotype[c].most_common(1)[0]
            if nk >= 0.5 * max(1, n_inst.get(c, 0)):
                also = f", also {ig.cls_str(k)}"
        prefix[c] = f"{ig.cls_str(c)} ({n_inst.get(c, 0)}{also}): "
        litpart[c] = ("; literals: " + ", ".join(f"{p} ({n})" for p, n in attrs[c].most_common(8))) if attrs.get(c) else ""
        chosen[c] = []
    rest = []
    for c in classes:
        cost = n_tokens(prefix[c]) + n_tokens(litpart[c]) + 1
        if used + cost > budget:
            break
        used += cost
        items = sorted(by_cls.get(c, []), key=lambda kv: -kv[1])
        for k, ((r, b), n) in enumerate(items):
            txt = f"{ig.rel_str(r)} -> {tgt(c, r, b)} ({n})"
            if k < per_class and used + n_tokens(txt) + 1 <= 0.8 * budget:
                chosen[c].append((n, txt))
                used += n_tokens(txt) + 1
            else:
                rest.append((n, c, txt))
    omitted = 0
    for n, c, txt in sorted(rest, key=lambda x: -x[0]):
        if used + n_tokens(txt) + 1 <= 0.9 * budget:
            chosen[c].append((n, txt))
            used += n_tokens(txt) + 1
        else:
            omitted += 1
    out = [head]
    for c in classes:
        if c not in prefix:
            continue
        parts = [t for _, t in sorted(chosen[c], key=lambda x: -x[0])]
        out.append(prefix[c] + (" | ".join(parts) if parts else "(no relations)") + litpart[c])
    for (a, r), cnt in sorted(uattrs.items(), key=lambda kv: -sum(kv[1].values())):
        line = f"[{ig.cls_str(a)} --{ig.rel_str(r)}--> untyped node]: literals " + ", ".join(
            f"{p} ({n})" for p, n in cnt.most_common(6))
        if used + n_tokens(line) > budget:
            break
        out.append(line)
        used += n_tokens(line)
    if omitted:
        out.append(f"... ({omitted} rarer relations omitted)")
    return "\n".join(out)
