"""Query graphs as action sequences over a building's schema graph (the 223P query-template decoder).

Schema tokens: classes, predicates, named values (IRIs used as objects without outgoing edges), untyped
intermediate nodes (one per class and predicate) and the LIT / IRI placeholders; schema steps connect them
(forward and, towards classes and untyped nodes, inverse).
A query is built by
  ANCHOR(class)        first variable,
  EXTEND(var, step)    new variable reached from var along a schema step,
  CONSTRAIN(var, step) var has the step's predicate with a named value,
  PROJECT(var, step)   project var itself (step -1) or its literal / IRI value along the step,
  STOP.
"""
import re

from common.rdf import local_name

ANCHOR, EXTEND, CONSTRAIN, PROJECT, STOP = 0, 1, 2, 3, 4
OPS = ["ANCHOR", "EXTEND", "CONSTRAIN", "PROJECT", "STOP"]
K_CLASS, K_PRED, K_VALUE, K_UNTYPED, K_LIT, K_IRI = 0, 1, 2, 3, 4, 5


class Schema:

    def __init__(self, s):
        self.s = s
        self.iri = s["tok_iri"]
        self.kind = s["tok_kind"].tolist()
        self.idx = {n: i for i, n in enumerate(self.iri)}
        self.src = s["step_src"].tolist()
        self.pred = s["step_pred"].tolist()
        self.dst = s["step_dst"].tolist()
        self.inv = s["step_inv"].tolist()
        self.n_steps = len(self.src)
        self.by_src = {}
        self.step_id = {}
        for m in range(self.n_steps):
            self.by_src.setdefault(self.src[m], []).append(m)
            self.step_id[(self.src[m], self.pred[m], self.dst[m], self.inv[m])] = m
        self.lit = self.idx["LIT"]
        self.iri_tok = self.idx.get("IRI", -1)

    def classes(self):
        return [i for i, k in enumerate(self.kind) if k == K_CLASS]

    def find_step(self, a, p, b):
        m = self.step_id.get((a, p, b, 0))
        if m is not None:
            return m, False
        m = self.step_id.get((b, p, a, 1))
        return (m, True) if m is not None else (None, None)


class State:
    def __init__(self):
        self.var_cls = []
        self.triples = []
        self.constraints = []
        self.proj = []
        self.done = False

    def copy(self):
        t = State()
        t.var_cls, t.triples = list(self.var_cls), list(self.triples)
        t.constraints, t.proj, t.done = list(self.constraints), list(self.proj), self.done
        return t

    def apply(self, sc, op, v, ref):
        if op == ANCHOR:
            self.var_cls.append(ref)
        elif op == EXTEND:
            new = len(self.var_cls)
            self.var_cls.append(sc.dst[ref])
            self.triples.append((new, sc.pred[ref], v) if sc.inv[ref] else (v, sc.pred[ref], new))
        elif op == CONSTRAIN:
            self.constraints.append((v, sc.pred[ref], sc.dst[ref]))
        elif op == PROJECT:
            self.proj.append((v, None if ref < 0 else sc.pred[ref]))
        elif op == STOP:
            self.done = True
        return self

    def signature(self, sc):
        t = tuple(sorted((sc.iri[self.var_cls[a]], sc.iri[p], sc.iri[self.var_cls[b]]) for a, p, b in self.triples))
        c = tuple(sorted((sc.iri[self.var_cls[v]], sc.iri[p], sc.iri[x]) for v, p, x in self.constraints))
        pr = tuple(sorted((sc.iri[self.var_cls[v]], sc.iri[p] if p is not None else "") for v, p in self.proj))
        return (sc.iri[self.var_cls[0]] if self.var_cls else "", t, c, pr)


def valid_actions(sc, st, max_vars=8, max_proj=6):
    if st.done:
        return []
    if not st.var_cls:
        return [(ANCHOR, -1, c) for c in sc.classes()]
    out = []
    for v, c in enumerate(st.var_cls):
        for m in sc.by_src.get(c, []):
            k = sc.kind[sc.dst[m]]
            if k in (K_CLASS, K_UNTYPED):
                if len(st.var_cls) < max_vars:
                    out.append((EXTEND, v, m))
            elif k == K_VALUE:
                if (v, sc.pred[m], sc.dst[m]) not in st.constraints:
                    out.append((CONSTRAIN, v, m))
            elif k in (K_LIT, K_IRI):
                if (v, sc.pred[m]) not in st.proj and len(st.proj) < max_proj:
                    out.append((PROJECT, v, m))
        if sc.kind[c] == K_CLASS and (v, None) not in st.proj and len(st.proj) < max_proj:
            out.append((PROJECT, v, -1))
    if st.proj:
        out.append((STOP, -1, -1))
    return out


def var_names(sc, st):
    names, used = [], {}
    for c in st.var_cls:
        iri = sc.iri[c]
        base = re.sub(r"[^a-z0-9]+", "_", local_name(iri).lower()).strip("_")[:24] or "x"
        if iri.startswith("UNTYPED["):
            base = "ref"
        used[base] = used.get(base, 0) + 1
        names.append(base if used[base] == 1 else f"{base}{used[base]}")
    return names


def to_sparql(sc, st, pfx, prefixes):
    names = var_names(sc, st)
    pats = []
    for v, c in enumerate(st.var_cls):
        if sc.kind[c] == K_CLASS:
            pats.append(f"?{names[v]} a {pfx(sc.iri[c])} .")
    for a, p, b in st.triples:
        pats.append(f"?{names[a]} {pfx(sc.iri[p])} ?{names[b]} .")
    for v, p, x in st.constraints:
        pats.append(f"?{names[v]} {pfx(sc.iri[p])} {pfx(sc.iri[x])} .")
    cols = []
    for v, p in st.proj:
        if p is None:
            cols.append(f"?{names[v]}")
        else:
            ln = re.sub(r"[^a-z0-9]+", "_", local_name(sc.iri[p]).lower()).strip("_")[:20]
            col = f"?{names[v]}_{ln}"
            pats.append(f"?{names[v]} {pfx(sc.iri[p])} {col} .")
            cols.append(col)
    if not cols:
        cols = [f"?{names[0]}"]
    pre = "\n".join(f"PREFIX {p}: <{ns}>" for p, ns in prefixes.items())
    return f"{pre}\nSELECT DISTINCT {' '.join(dict.fromkeys(cols))} WHERE {{\n  " + "\n  ".join(pats) + "\n}"


def replay(sc, actions):
    st = State()
    for op, v, ref in actions:
        st.apply(sc, op, v, ref)
    return st
