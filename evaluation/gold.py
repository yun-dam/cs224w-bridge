"""Gold answer rows of the BuildingQA queries, and the prefix handling shared with answer re-execution.

Each gold query is executed (prefixes of the building's Turtle file added where missing, 300 s timeout) on the
evaluation building (ABox + ontology).

python -m evaluation.gold
Output: runs/data/buildingqa_gold.json
"""
import argparse
import json
import re

import pyoxigraph as ox

from common import buildingqa as bq
from common.rdf import make_store, run_with_timeout, tbox_path, term_str
from evaluation.qsets import GOLD

STD_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "brick": "https://brickschema.org/schema/Brick#",
    "ref": "https://brickschema.org/schema/Brick/ref#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "s223": "http://data.ashrae.org/standard223#",
    "owl": "http://www.w3.org/2002/07/owl#",
}


def ttl_prefix_block(ttl):
    out = dict(STD_PREFIXES)
    with open(ttl, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s*@?prefix\s+(\w*):\s*<([^>]+)>", line, re.I)
            if m:
                out[m.group(1)] = m.group(2)
            elif line.strip() and not line.lstrip().upper().startswith(("@", "#", "PREFIX")):
                break
    return out


def with_prefixes(sparql, prefixes):
    declared = set(re.findall(r"PREFIX\s+(\w*):", sparql, re.I))
    body = re.sub(r"<[^>]*>|\"[^\"]*\"", " ", sparql)
    used = set(re.findall(r"(?<![\w?$])([A-Za-z][\w\-]*):[A-Za-z_]", body))
    add = [f"PREFIX {p}: <{prefixes[p]}>" for p in sorted(used - declared) if p in prefixes]
    return ("\n".join(add) + "\n" + sparql) if add else sparql


def main():
    gold = {}
    for f in sorted((bq.BQ / "Benchmark_QA_pairs").glob("*_combined.json")):
        for rec in json.loads(f.read_text(encoding="utf-8")):
            b = rec["building_id"].replace(".ttl", "")
            store = make_store(bq.ttl(b), tbox_path(bq.stratum(b)), abox_format=ox.RdfFormat.TURTLE)
            ttl_prefixes = ttl_prefix_block(bq.ttl(b))
            for q in rec["queries"]:
                rows, err = run_with_timeout(store, with_prefixes(q["sparql_query"], ttl_prefixes), timeout=300)
                rows_out = []
                pv = re.findall(r"\?(\w+)", re.search(r"SELECT\s+(.+?)\s+WHERE", q["sparql_query"], re.I | re.S).group(1))
                for sol in rows or []:
                    d = {}
                    for v in dict.fromkeys(pv):
                        try:
                            x = sol[v]
                        except Exception:
                            x = None
                        if x is not None:
                            d[v] = {"value": term_str(x)}
                    if d:
                        rows_out.append(d)
                gold[q["query_id"]] = {"building": b, "n_rows": len(rows_out), "error": err, "rows": rows_out}
                print(b, q["query_id"], len(rows_out), err or "", flush=True)
    GOLD.parent.mkdir(parents=True, exist_ok=True)
    GOLD.write_text(json.dumps(gold))
    print("saved", GOLD, len(gold))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
