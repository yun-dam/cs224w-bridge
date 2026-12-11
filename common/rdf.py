"""RDF helpers shared by the retriever and the evaluation.

Building graphs are cached as N-Triples with skolemized blank nodes, loaded into Oxigraph stores (ABox and
ontology TBox in two named graphs, queried as their union) and queried with a wall-clock timeout.
"""
import threading
from pathlib import Path

import pyoxigraph as ox

ROOT = Path(__file__).resolve().parent.parent
ONTO = ROOT / "data" / "BuildingQA" / "bschema" / "ontologies"
NT_DIR = ROOT / "runs" / "data" / "nt"
TBOX_BRICK = ONTO / "Brick.ttl"
TBOX_223P = ONTO / "223p.ttl"

ABOX_G = ox.NamedNode("urn:graph:abox")
TBOX_G = ox.NamedNode("urn:graph:tbox")

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SUBCLASS = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SKOS_DEF = "http://www.w3.org/2004/02/skos/core#definition"
RDFS_COMMENT = "http://www.w3.org/2000/01/rdf-schema#comment"
OWL = "http://www.w3.org/2002/07/owl#"
S223 = "http://data.ashrae.org/standard223#"
BRICK = "https://brickschema.org/schema/Brick#"


def tbox_path(stratum):
    """Ontology of a building: ASHRAE 223P for stratum "s223", Brick otherwise."""
    return TBOX_223P if stratum == "s223" else TBOX_BRICK


def _skolem(term, prefix):
    if isinstance(term, ox.BlankNode):
        return ox.NamedNode(f"urn:bnode:{prefix}:{term.value}")
    return term


def load_triples(path, prefix):
    """Triples of a Turtle file with blank nodes replaced by urn:bnode:<prefix>:<id> IRIs."""
    out = []
    for q in ox.parse(path=str(path), format=ox.RdfFormat.TURTLE):
        s, p, o = _skolem(q.subject, prefix), q.predicate, _skolem(q.object, prefix)
        out.append(ox.Triple(s, p, o))
    return out


def nt_cache(name, ttl_path):
    """Skolemized N-Triples copy of a Turtle file, written once to runs/data/nt/<name>.nt."""
    NT_DIR.mkdir(parents=True, exist_ok=True)
    nt = NT_DIR / f"{name}.nt"
    if not nt.exists():
        ox.serialize(load_triples(ttl_path, name), output=str(nt), format=ox.RdfFormat.N_TRIPLES)
    return nt


def read_nt(path):
    return list(ox.parse(path=str(path), format=ox.RdfFormat.N_TRIPLES))


_TBOX_CACHE = {}


def tbox_triples(path):
    path = Path(path)
    if path not in _TBOX_CACHE:
        _TBOX_CACHE[path] = load_triples(path, "tbox")
    return _TBOX_CACHE[path]


def make_store(abox_path, tbox, abox_format=ox.RdfFormat.N_TRIPLES):
    st = ox.Store()
    st.bulk_load(path=str(abox_path), format=abox_format, to_graph=ABOX_G)
    st.bulk_extend(ox.Quad(t.subject, t.predicate, t.object, TBOX_G) for t in tbox_triples(tbox))
    return st


def term_str(t):
    if isinstance(t, ox.NamedNode):
        return t.value
    if isinstance(t, ox.BlankNode):
        return "_:" + t.value
    if isinstance(t, ox.Literal):
        return t.value
    return str(t)


def local_name(iri):
    for sep in ("#", "/", ":"):
        if sep in iri:
            iri = iri.rsplit(sep, 1)[-1]
    return iri


def subclass_closure(triples):
    """(class -> set of its ancestors including itself, class -> direct parents) from rdfs:subClassOf."""
    parents = {}
    for t in triples:
        if t.predicate.value == SUBCLASS and isinstance(t.object, ox.NamedNode):
            parents.setdefault(t.subject.value, set()).add(t.object.value)
    memo = {}

    def anc(c, stack=()):
        if c in memo:
            return memo[c]
        res = {c}
        for p in parents.get(c, ()):
            if p not in stack:
                res |= anc(p, stack + (c,))
        memo[c] = res
        return res

    for c in list(parents):
        anc(c)
    return memo, parents


def _run(store, q, box):
    try:
        box["rows"] = list(store.query(q, use_default_graph_as_union=True))
    except Exception as e:
        box["err"] = f"{type(e).__name__}: {e}"[:300]


def run_with_timeout(store, q, timeout=60):
    """(solutions, None), (None, error message) or (None, "timeout")."""
    box = {}
    t = threading.Thread(target=_run, args=(store, q, box), daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return None, "timeout"
    return box.get("rows"), box.get("err")
