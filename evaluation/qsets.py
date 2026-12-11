"""Question list, gold rows and output locations of the BuildingQA evaluation."""
import json
from functools import lru_cache

from common.buildingqa import question, questions
from common.rdf import ROOT

OUT_ROOT = ROOT / "runs" / "e2e_bkgqa"
CONTEXT_DIR = ROOT / "artifacts" / "contexts" / "buildingqa"
GOLD = ROOT / "runs" / "data" / "buildingqa_gold.json"

__all__ = ["questions", "question", "safe", "gold", "OUT_ROOT", "CONTEXT_DIR"]


def safe(qkey):
    """File-name form of a question key."""
    return qkey.replace("#", "_q").replace("::", "__")


@lru_cache(maxsize=None)
def gold():
    g = json.loads(GOLD.read_text())
    return {k: v["rows"] for k, v in g.items()}
