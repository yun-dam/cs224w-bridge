import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def queries(block):
    out, cur = [], None
    for line in block.split("\n"):
        if line.startswith("SELECT"):
            cur = [line]
        elif cur is not None:
            if line.startswith("sample:"):
                out.append("\n".join(cur))
                cur = None
            else:
                cur.append(line)
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
a = ap.parse_args()
for config in ("E1", "E5", "E9"):
    x = json.loads((ROOT / a.a / f"contexts_{config}.json").read_text(encoding="utf-8"))
    y = json.loads((ROOT / a.b / f"contexts_{config}.json").read_text(encoding="utf-8"))
    keys = sorted(set(x) & set(y))
    same = sum(x[k]["block"] == y[k]["block"] for k in keys)
    line = f"{config}: {same}/{len(keys)} identical blocks"
    if config == "E9":
        line += f", {sum(queries(x[k]['block']) == queries(y[k]['block']) for k in keys)}/{len(keys)} identical candidate query lists"
    print(line)
