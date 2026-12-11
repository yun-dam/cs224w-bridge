"""File layout of the retriever and the buildings it handles.

Two kinds of buildings go through the same pipeline:
  * training buildings of Build2SPARQL (lists in retriever/data/buildings.json: the train / val split, the
    Brick / ASHRAE 223P groups used for the specialised retrievers, and the 223P buildings whose long-path
    synthetic questions enter the 223P training samples with their paraphrases);
  * the BuildingQA evaluation buildings (inference only; their derived files carry a "bq_" prefix).

Command-line tools accept building ids and the group names "training" (train + val), "train", "val", "brick",
"s223", "long_paraphrased" and "buildingqa".
"""
import json
from functools import lru_cache
from pathlib import Path

from common import buildingqa as bq
from common.rdf import ROOT, nt_cache

RUNS = ROOT / "runs"
TTL_DIR = RUNS / "data" / "ttl"
CLEAN_DIR = RUNS / "data" / "clean"
GRAPH_DIR = RUNS / "graphs"
LABEL_DIR = RUNS / "labels"
SYNTH_DIR = RUNS / "synth"
SYNTH_LONG_DIR = RUNS / "synth_long"
PREP_DIR = RUNS / "prep"
QT_SCHEMA_DIR = RUNS / "qt" / "schema"
QT_LABEL_DIR = RUNS / "qt" / "labels"
CKPT_DIR = RUNS / "checkpoints"
CONTEXT_DIR = RUNS / "contexts"
B2S_DIR = ROOT / "data" / "Build2SPARQL_v1.0"
DATA = Path(__file__).resolve().parent / "data"
PARAPHRASES = DATA / "paraphrases.jsonl.gz"
TYPINGS = ("deepest", "specific")


@lru_cache(maxsize=None)
def buildings():
    return json.loads((DATA / "buildings.json").read_text())


def training_buildings():
    return buildings()["train"] + buildings()["val"]


def expand(names):
    """Building ids for a list of ids and group names, in order, without duplicates."""
    groups = {"training": training_buildings, "train": lambda: buildings()["train"],
              "val": lambda: buildings()["val"], "brick": lambda: buildings()["brick"],
              "s223": lambda: buildings()["s223"], "long_paraphrased": lambda: buildings()["long_paraphrased"],
              "buildingqa": lambda: list(bq.BUILDINGS)}
    out = []
    for n in names:
        out += groups[n]() if n in groups else [n]
    return list(dict.fromkeys(out))


def split_of(b):
    for k in ("train", "val"):
        if b in buildings()[k]:
            return k
    return None


def is_eval(b):
    return b in bq.BUILDINGS


def name(b):
    return bq.name(b) if is_eval(b) else b


def stratum(b):
    """ "s223" for ASHRAE 223P buildings, "brick" for Brick buildings."""
    if is_eval(b):
        return bq.stratum(b)
    return "s223" if b in buildings()["s223"] else "brick"


def ttl(b):
    """Source Turtle file. 223P training buildings use the compiled open223 model."""
    if is_eval(b):
        return bq.ttl(b)
    return TTL_DIR / (f"{b}.compiled.ttl" if stratum(b) == "s223" else f"{b}.ttl")


def raw_nt(b):
    """Skolemized N-Triples of the source graph."""
    if is_eval(b):
        return nt_cache(name(b), ttl(b))
    return nt_cache(b + "@compiled" if stratum(b) == "s223" else b, ttl(b))


def clean_nt(b):
    """N-Triples after the ontology-term filter (retriever.clean)."""
    return CLEAN_DIR / f"{name(b)}.nt"


def graph_path(b, typing, attributes=True):
    """Graph tensors of a building: with literal attribute nodes (GNN input) or without (E1 / E5 contexts)."""
    return GRAPH_DIR / (typing if attributes else f"{typing}_entity") / f"{name(b)}.pt"


def qt_schema_path(b):
    return QT_SCHEMA_DIR / f"{name(b)}.pt"
