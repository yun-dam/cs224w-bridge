"""The BuildingQA benchmark (data/BuildingQA): evaluation buildings, their ontology and the question list."""
import json
from functools import lru_cache

from common.rdf import ROOT, tbox_path

BQ = ROOT / "data" / "BuildingQA"
EVAL_DIR = BQ / "eval_buildings"
BUILDINGS = ["TUC_building", "dflexlibs_multizone", "bldg11", "b59"]


def stratum(b):
    """b59 is the ASHRAE 223P building; the other evaluation buildings are Brick."""
    return "s223" if b == "b59" else "brick"


def ttl(b):
    return EVAL_DIR / f"{b}.ttl"


def name(b):
    """File name used for the derived graphs of an evaluation building (keeps them apart from training ids)."""
    return "bq_" + b


@lru_cache(maxsize=None)
def questions():
    out = []
    for f in sorted((BQ / "Benchmark_QA_pairs").glob("*_combined.json")):
        for rec in json.loads(f.read_text(encoding="utf-8")):
            b = rec["building_id"].replace(".ttl", "")
            for q in rec["queries"]:
                for x in q["questions"]:
                    out.append({"qkey": f"{q['query_id']}#{x['question_number']}", "qid": q["query_id"],
                                "building": b, "group": b, "text": x["text"], "source": x["source"],
                                "ttl": str(ttl(b)), "tbox": str(tbox_path(stratum(b)))})
    return tuple(out)


def question(qkey):
    for q in questions():
        if q["qkey"] == qkey:
            return q
    raise KeyError(qkey)
