"""Graph tensors of a building for the GNN and the context builders.

Nodes: ABox instances (including skolemized blank nodes), optionally one ATTRIBUTE node per kept literal triple
(s, p, "lit") with text "<predicate>: <literal>", and the ontology classes used by the building plus their
ancestors. Node order is instances | attribute nodes | classes. Edges: ABox predicates, rdf:type,
rdfs:subClassOf and one inverse per edge type (relation 2k forward, 2k+1 inverse). Node and relation texts are
encoded with frozen all-MiniLM-L6-v2 (384-d). The relation graph connects relation types that share an
entity (head-head, head-tail, tail-head, tail-tail).

Every instance gets one primary type, by one of two typing rules:
  deepest   the asserted type with the most ontology ancestors (ties: lexical order); Brick retriever.
  specific  asserted types that are ancestors of another asserted type are dropped; among the rest the rarest
            class of the building, then a building-defined class (absent from the ontology), then the deepest,
            then lexical order; ASHRAE 223P retriever. It keeps building-specific subclasses that carry no
            subClassOf declaration and classes missing from the ontology release.

python -m retriever.graph [--buildings training buildingqa] [--force]
Output: runs/graphs/<typing>/<building>.pt (with attribute nodes) and runs/graphs/<typing>_entity/<building>.pt
"""
import argparse
import collections
import hashlib
import re
import time

import pyoxigraph as ox
import torch

from common.rdf import (BRICK, LABEL, OWL, RDF_TYPE, RDFS_COMMENT, S223, SKOS_DEF, SUBCLASS, local_name,
                        read_nt, subclass_closure, tbox_path, tbox_triples)
from retriever import paths

ENC_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_ATTR_PER_SUBJ = 12
MAX_LIT_CHARS = 160
_ENC = None


def encoder():
    global _ENC
    if _ENC is None:
        from sentence_transformers import SentenceTransformer
        _ENC = SentenceTransformer(ENC_NAME, device="cuda" if torch.cuda.is_available() else "cpu")
    return _ENC


@torch.no_grad()
def embed(texts, bs=512):
    if not texts:
        return torch.zeros(0, 384)
    v = encoder().encode(texts, batch_size=bs, convert_to_tensor=True, normalize_embeddings=True,
                         show_progress_bar=False)
    return v.float().cpu()


class CachedEmbedder:
    """embed() that reuses the vectors of texts already present in previously built graphs."""

    def __init__(self):
        self.cache = {}

    def add(self, g):
        for t, v in zip(g["texts"], g["x"]):
            self.cache.setdefault(t, v)
        for t, v in zip(g["rel_texts"], g["rel_x"]):
            self.cache.setdefault(t, v)

    def __call__(self, texts):
        miss = [i for i, t in enumerate(texts) if t not in self.cache]
        if miss:
            v = embed([texts[i] for i in miss])
            for j, i in enumerate(miss):
                self.cache[texts[i]] = v[j].half()
        return torch.stack([self.cache[t].float() for t in texts]) if texts else torch.zeros(0, 384)


# ----------------------------------------------------------------------------- primary types
def deepest_type(types, anc):
    if not types:
        return None
    return sorted(types, key=lambda c: (-len(anc.get(c, {c})), c))[0]


def specific_type(types, anc, counts, tbox):
    if not types:
        return None
    ts = set(types)
    red = {t for t in ts if any(t != u and t in anc.get(u, {u}) for u in ts)}
    cand = (ts - red) or ts
    return sorted(cand, key=lambda c: (counts.get(c, 0), 0 if c not in tbox else 1, -len(anc.get(c, {c})), c))[0]


def primary_types(types, anc, tb_triples, typing):
    """node -> primary class for every typed node (types: node -> set of asserted classes)."""
    if typing == "deepest":
        return {s: deepest_type(ts, anc) for s, ts in types.items()}
    counts = collections.Counter()
    for ts in types.values():
        counts.update(ts)
    tbox = {t.subject.value for t in tb_triples}
    return {s: specific_type(ts, anc, counts, tbox) for s, ts in types.items()}


# ----------------------------------------------------------------------------- literals and attribute nodes
def attr_id(s, p, lit):
    h = hashlib.sha1(f"{s}\x00{p}\x00{lit}".encode("utf-8")).hexdigest()[:20]
    return f"lit:{h}"


def is_attr(n):
    return n.startswith("lit:")


def kept_literals(abox):
    """subject -> [(p, lexical)] kept as attribute nodes: rdfs:label first, then (p, value) order, at most 12."""
    per = collections.defaultdict(set)
    for t in abox:
        if isinstance(t.object, ox.Literal):
            s, p = t.subject.value, t.predicate.value
            if s.startswith(OWL) or p.startswith(OWL):
                continue
            per[s].add((p, t.object.value))
    out = {}
    for s, items in per.items():
        items = sorted(items, key=lambda x: (x[0] != LABEL, x[0], x[1]))
        out[s] = items[:MAX_ATTR_PER_SUBJ]
    return out


def kept_attr_ids(abox):
    return {attr_id(s, p, v) for s, its in kept_literals(abox).items() for p, v in its}


# ----------------------------------------------------------------------------- texts
def split_name(s):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    s = re.sub(r"[_\-\.\/:#]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def prefix_of(iri):
    if iri.startswith(BRICK):
        return "brick"
    if iri.startswith(S223):
        return "s223"
    if "brickschema.org/schema/Brick/ref" in iri:
        return "ref"
    if iri.startswith("http://www.w3.org/1999/02/22-rdf-syntax-ns#"):
        return "rdf"
    if iri.startswith("http://www.w3.org/2000/01/rdf-schema#"):
        return "rdfs"
    if "qudt.org" in iri:
        return "qudt"
    return ""


def rel_text(iri, inverse=False):
    t = split_name(local_name(iri))
    p = prefix_of(iri)
    t = f"{p} {t}".strip()
    return f"inverse of {t}" if inverse else t


def tbox_info(tb_triples):
    labels, defs = {}, {}
    for t in tb_triples:
        pv = t.predicate.value
        if isinstance(t.object, ox.Literal):
            if pv == SKOS_DEF or (pv == RDFS_COMMENT and t.subject.value not in defs):
                defs[t.subject.value] = t.object.value
            elif pv == LABEL:
                labels.setdefault(t.subject.value, t.object.value)
    return labels, defs


# ----------------------------------------------------------------------------- graph
def relation_graph(ei, et):
    """Meta-relations between relation types: 0 head-head, 1 head-tail, 2 tail-head, 3 tail-tail."""
    heads, tails = collections.defaultdict(set), collections.defaultdict(set)
    for s, d, r in zip(ei[0].tolist(), ei[1].tolist(), et.tolist()):
        heads[s].add(r)
        tails[d].add(r)
    meta = {k: set() for k in range(4)}
    for v in set(heads) | set(tails):
        H, T = heads.get(v, ()), tails.get(v, ())
        for a in H:
            for b in H:
                if a != b:
                    meta[0].add((a, b))
            for b in T:
                meta[1].add((a, b))
        for a in T:
            for b in H:
                meta[2].add((a, b))
            for b in T:
                if a != b:
                    meta[3].add((a, b))
    rs, rd, rt = [], [], []
    for k, pairs in meta.items():
        for a, b in sorted(pairs):
            rs.append(a); rd.append(b); rt.append(k)
    return torch.tensor([rs, rd], dtype=torch.long), torch.tensor(rt, dtype=torch.long)


def build(name, nt_path, stratum, typing, attributes=True, embed_fn=embed):
    tb_triples = tbox_triples(tbox_path(stratum))
    abox = read_nt(nt_path)
    anc, parents = subclass_closure(tb_triples + abox)
    tlabels, tdefs = tbox_info(tb_triples)
    kept = kept_literals(abox) if attributes else {}

    inst, lits, labels = {}, collections.defaultdict(list), {}
    types = collections.defaultdict(set)
    triples = []
    for t in abox:
        s, p, o = t.subject.value, t.predicate.value, t.object
        if p == SUBCLASS or s.startswith(OWL) or p.startswith(OWL):
            continue
        if isinstance(o, ox.Literal):
            inst.setdefault(s, None)
            if p == LABEL:
                labels.setdefault(s, o.value)
            else:
                lits[s].append(f"{split_name(local_name(p))} {o.value}")
            continue
        if p == RDF_TYPE:
            if o.value.startswith(OWL):
                continue
            inst.setdefault(s, None)
            types[s].add(o.value)
            continue
        inst.setdefault(s, None)
        inst.setdefault(o.value, None)
        triples.append((s, p, o.value))
    classes = set()
    for ts in types.values():
        for c in ts:
            classes |= {a for a in anc.get(c, {c}) if not a.startswith(OWL)}
    inst_ids = [n for n in inst if n not in classes]
    inst_set = set(inst_ids)
    attr_ids, attr_text, attr_triples = [], [], []
    for s in inst_ids:
        for p, v in kept.get(s, ()):
            a = attr_id(s, p, v)
            attr_ids.append(a)
            attr_text.append(f"{split_name(local_name(p))}: {v}"[: MAX_LIT_CHARS + 40])
            attr_triples.append((s, p, a))
    cls_ids = sorted(classes)
    node_ids = inst_ids + attr_ids + cls_ids
    idx = {n: i for i, n in enumerate(node_ids)}
    assert len(idx) == len(node_ids), "duplicate node ids"
    n_inst = len(inst_ids) + len(attr_ids)

    prim_of = primary_types(types, anc, tb_triples, typing)
    prim = ([idx.get(prim_of.get(n), -1) if prim_of.get(n) else -1 for n in inst_ids]
            + [-1] * len(attr_ids) + [-1] * len(cls_ids))

    preds = sorted({p for _, p, _ in triples} | {p for _, p, _ in attr_triples} | {RDF_TYPE, SUBCLASS})
    pid = {p: i for i, p in enumerate(preds)}
    src, dst, rel = [], [], []

    def add(s, p, o):
        src.append(idx[s]); dst.append(idx[o]); rel.append(2 * pid[p])

    for s, p, o in triples:
        if s in idx and o in idx:
            add(s, p, o)
    for s, p, a in attr_triples:
        add(s, p, a)
    for s, ts in types.items():
        if s in inst_set:
            for c in sorted(ts):
                if c in idx:
                    add(s, RDF_TYPE, c)
    for c in cls_ids:
        for pa in sorted(parents.get(c, ())):
            if pa in idx and pa != c:
                add(c, SUBCLASS, pa)
    E = len(src)
    ei = torch.tensor([src + dst, dst + src], dtype=torch.long)
    et = torch.tensor(rel + [r + 1 for r in rel], dtype=torch.long)

    texts = []
    for n in inst_ids:
        parts = []
        if not n.startswith("urn:bnode:"):
            parts.append(split_name(local_name(n)))
        if n in labels:
            parts.append(labels[n])
        pc = prim_of.get(n)
        if pc:
            parts.append(split_name(local_name(pc)))
        if lits.get(n):
            parts.append(" ; ".join(lits[n])[:MAX_LIT_CHARS])
        texts.append(" | ".join(x for x in parts if x) or "entity")
    texts += attr_text
    for c in cls_ids:
        cname = tlabels.get(c) or split_name(local_name(c))
        texts.append(f"{prefix_of(c)} class {cname}. {tdefs.get(c, '')}"[:300])
    rel_names, rel_texts = [], []
    for p in preds:
        rel_names += [p, "^" + p]
        rel_texts += [rel_text(p), rel_text(p, inverse=True)]
    rg, rgt = relation_graph(ei, et)
    return {
        "building": name, "stratum": stratum, "typing": typing,
        "node_ids": node_ids, "n_inst": n_inst, "n_attr": len(attr_ids),
        "is_class": torch.tensor([0] * n_inst + [1] * len(cls_ids), dtype=torch.bool),
        "is_attr": torch.tensor([0] * len(inst_ids) + [1] * len(attr_ids) + [0] * len(cls_ids), dtype=torch.bool),
        "primary_type": torch.tensor(prim, dtype=torch.long),
        "texts": texts, "x": embed_fn(texts).half(),
        "edge_index": ei, "edge_type": et, "n_fwd_edges": E,
        "rel_names": rel_names, "rel_texts": rel_texts, "rel_x": embed_fn(rel_texts).half(),
        "rel_graph": rg, "rel_graph_type": rgt,
    }


def schema_graph(g):
    """Class-level steps (primary type, relation, primary type) -> instance edge ids, and adjacency over them."""
    pt = g["primary_type"]
    ei, et = g["edge_index"], g["edge_type"]
    names = g["rel_names"]
    skip = {i for i, n in enumerate(names) if n.lstrip("^") in (RDF_TYPE, SUBCLASS)}
    steps = collections.defaultdict(list)
    for e in range(ei.size(1)):
        r = int(et[e])
        if r in skip:
            continue
        a, b = int(pt[ei[0, e]]), int(pt[ei[1, e]])
        if a < 0 or b < 0:
            continue
        steps[(a, r, b)].append(e)
    adj = collections.defaultdict(set)
    for (a, r, b) in steps:
        adj[a].add((r, b))
    return steps, {k: sorted(v) for k, v in adj.items()}


def build_all(buildings, force=False):
    """Both typings, with and without attribute nodes. The "specific" graphs are encoded first; the "deepest"
    graphs reuse their text vectors, so identical texts get identical features in both typings."""
    cache = None
    for typing in ("specific", "deepest"):
        if typing == "deepest":
            cache = CachedEmbedder()
            for b in buildings:
                for attributes in (True, False):
                    f = paths.graph_path(b, "specific", attributes)
                    if f.exists():
                        cache.add(torch.load(f, weights_only=False))
        for b in buildings:
            for attributes in (True, False):
                out = paths.graph_path(b, typing, attributes)
                if out.exists() and not force:
                    continue
                t0 = time.time()
                g = build(paths.name(b), paths.clean_nt(b), paths.stratum(b), typing, attributes,
                          embed_fn=cache if typing == "deepest" else embed)
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(g, out)
                print(f"{out.parent.name}/{b}: nodes={len(g['node_ids'])} attr={g['n_attr']} "
                      f"cls={int(g['is_class'].sum())} edges={g['edge_index'].shape[1]} rels={len(g['rel_names'])} "
                      f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training", "buildingqa"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build_all(paths.expand(a.buildings), a.force)
