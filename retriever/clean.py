"""Ontology-term filter: remove embedded vocabulary (ontology headers, TBox copies, SHACL shapes) from a building graph.

Every triple whose SUBJECT is a vocabulary term is dropped, so that embedded ontologies do not become instances.
A subject is removed if
  (1) its IRI lies in a vocabulary namespace (Brick, 223P, QUDT, SHACL, OWL, RDF(S), SOSA, ...; for 223P every
      http://data.ashrae.org/standard223* IRI except the instance-data spaces .../data/...), or
  (2) it is typed with a schema type (owl:Class, owl:*Property, owl:Ontology, rdfs:Class, sh:NodeShape, ...), or
  (3) it is a blank node referenced only by removed subjects (iterated to a fixpoint).
Objects are never touched, so values such as unit:DEG_F or class IRIs are kept.

python -m retriever.clean [--buildings training buildingqa] [--force]
Output: runs/data/clean/<building>.nt (bq_<building>.nt for BuildingQA buildings)
"""
import argparse
import collections
import re
import time

import pyoxigraph as ox

from common.rdf import OWL, RDF_TYPE
from retriever import paths

VOCAB_PREFIXES = (
    "http://data.ashrae.org/bacnet/",
    "http://www.w3.org/ns/shacl#", OWL, "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#", "http://www.w3.org/2001/XMLSchema#",
    "http://www.w3.org/2004/02/skos/core#", "http://www.w3.org/ns/sosa/", "http://www.w3.org/ns/ssn/",
    "http://www.w3.org/ns/prov#", "http://www.w3.org/ns/dcat#", "http://purl.org/dc/terms/",
    "http://purl.org/dc/elements/1.1/", "http://purl.org/vocab/vann/", "http://xmlns.com/foaf/0.1/",
    "http://qudt.org/", "https://qudt.org/", "http://www.linkedmodel.org/", "http://voag.linkedmodel.org/",
    "https://w3id.org/rec", "https://w3id.org/bot#", "https://project-haystack.org/", "http://project-haystack.org/",
)
S223_BASE = "http://data.ashrae.org/standard223"
BRICK_RE = re.compile(r"^https?://brickschema\.org/schema/(\d[\d.]*/)?(Brick|BrickShape|BrickTag)(/ref|/tag)?([#/]|$)")
SH = "http://www.w3.org/ns/shacl#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
SCHEMA_TYPES = {OWL + x for x in (
    "Class", "ObjectProperty", "DatatypeProperty", "AnnotationProperty", "Ontology", "Restriction",
    "TransitiveProperty", "SymmetricProperty", "FunctionalProperty", "InverseFunctionalProperty",
    "AsymmetricProperty", "ReflexiveProperty", "IrreflexiveProperty", "AllDisjointClasses", "AllDifferent",
    "OntologyProperty", "DeprecatedClass", "DeprecatedProperty")} | {
    RDF + "Property", RDFS + "Class", RDFS + "Datatype", RDFS + "ContainerMembershipProperty"} | {
    SH + x for x in ("NodeShape", "PropertyShape", "Shape", "SPARQLRule", "TripleRule", "SPARQLConstraint",
                     "SPARQLFunction", "SPARQLTarget", "SPARQLTargetType", "ConstraintComponent",
                     "PrefixDeclaration", "SPARQLAskValidator", "SPARQLSelectValidator", "Parameter",
                     "JSRule", "JSConstraint", "Function", "Rule", "Target", "TargetType")}


def vocab_ns(iri):
    """Vocabulary namespace of an IRI, or None for instance data."""
    if iri.startswith(S223_BASE):
        return None if "/data/" in iri[len(S223_BASE):] else "s223"
    if BRICK_RE.match(iri):
        return "brick"
    for p in VOCAB_PREFIXES:
        if iri.startswith(p):
            return p
    return None


def ns_of(iri):
    m = re.match(r"(.*[#/:])", iri)
    return m.group(1) if m else iri


def clean_triples(triples):
    """(kept triples, statistics)."""
    by_subj = collections.defaultdict(list)
    refs = collections.defaultdict(set)
    for t in triples:
        s = t.subject.value
        by_subj[s].append(t)
        if isinstance(t.object, ox.NamedNode):
            refs[t.object.value].add(s)
    removed, why = set(), collections.Counter()
    ns_counts = collections.Counter()
    for s, ts in by_subj.items():
        if s.startswith("urn:bnode:"):
            continue
        ns = vocab_ns(s)
        if ns:
            removed.add(s); why["namespace"] += 1; ns_counts[ns] += len(ts)
            continue
        if any(t.predicate.value == RDF_TYPE and t.object.value in SCHEMA_TYPES for t in ts):
            removed.add(s); why["schema_type"] += 1; ns_counts["typed:" + ns_of(s)] += len(ts)
    for s, ts in by_subj.items():
        if s.startswith("urn:bnode:") and any(t.predicate.value == RDF_TYPE and t.object.value in SCHEMA_TYPES
                                              for t in ts):
            removed.add(s); why["schema_type_bnode"] += 1; ns_counts["bnode"] += len(ts)
    changed = True
    while changed:
        changed = False
        for s in by_subj:
            if s in removed or not s.startswith("urn:bnode:"):
                continue
            r = refs.get(s)
            if r and r <= removed:
                removed.add(s); why["orphan_bnode"] += 1; ns_counts["bnode"] += len(by_subj[s])
                changed = True
    kept = [t for t in triples if t.subject.value not in removed]
    stats = {"triples_in": len(triples), "triples_out": len(kept), "triples_removed": len(triples) - len(kept),
             "subjects_removed": len(removed), "by_rule": dict(why),
             "triples_removed_by_ns": dict(ns_counts.most_common())}
    return kept, stats


def clean_file(src_nt, dst_nt):
    triples = list(ox.parse(path=str(src_nt), format=ox.RdfFormat.N_TRIPLES))
    kept, st = clean_triples(triples)
    dst_nt.parent.mkdir(parents=True, exist_ok=True)
    ox.serialize(kept, output=str(dst_nt), format=ox.RdfFormat.N_TRIPLES)
    return st


def main(buildings, force=False):
    t0 = time.time()
    for b in buildings:
        dst = paths.clean_nt(b)
        if dst.exists() and not force:
            continue
        s = clean_file(paths.raw_nt(b), dst)
        print(f"{b}: removed {s['triples_removed']}/{s['triples_in']} triples, {s['subjects_removed']} subjects "
              f"{s['by_rule']}", flush=True)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buildings", nargs="*", default=["training", "buildingqa"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(paths.expand(a.buildings), a.force)
