"""Data, test metrics and the Text-kNN row for the retriever comparison (Table 3).

Training and validation reuse retriever.train unchanged (batch_loss: node / answer BCE, edge BCE inside the
3-hop region of the top-64 nodes, path InfoNCE; eval_paths: path Hit@k and node R@k), so every model here is
trained exactly like the NBFNet-QC retriever and only the model differs.

Test metrics, per question, on the 33 held-out Build2SPARQL buildings (brickqa_g_split.json):
  node R@{10,50}, edge R@{50,200} (edges ranked inside the 3-hop region of the top-64 nodes),
  path Hit@{1,5,10} over [gold class path + up to 63 candidates], answer F1 at sigmoid > 0.5
  (Text-kNN: top-10 nodes).

Data: the prepared samples of retriever.prep (one file per building plus qemb.pt), e.g. runs/prep/brick.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from retriever import paths  # noqa: E402
from retriever.graph import embed  # noqa: E402
from retriever.train import edge_region, path_logits  # noqa: E402

HERE = Path(__file__).resolve().parent
SPLIT_FILE = HERE / "brickqa_g_split.json"
CKPT = paths.RUNS / "ckpt_exp"
OUT = paths.RUNS / "exp"
GT_KEYS = ["x", "edge_index", "edge_type", "rel_x", "rel_graph", "rel_graph_type", "is_class"]
BRICK_STRATA = ("buildgraph", "mortar-brick", "brick-reference")  # Table 3 pools these three


def split():
    """154 / 9 / 33 train / val / test buildings; train and val equal retriever/data/buildings.json."""
    return json.loads(SPLIT_FILE.read_text())


def prep_dir(name_or_path):
    """A directory name under runs/prep (e.g. brick) or a path to a prepared-sample directory."""
    p = Path(name_or_path)
    return p if p.is_absolute() or len(p.parts) > 1 else paths.PREP_DIR / name_or_path


def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load(pdir, names, sources=None, limit=None):
    """Prepared buildings, keeping only samples whose source is in `sources` (b2s, synth, synth_long)."""
    out = []
    for b in names[:limit] if limit else names:
        f = pdir / f"{b}.pt"
        if f.exists():
            d = torch.load(f, weights_only=False)
            if sources:
                d["samples"] = [s for s in d["samples"] if s["source"] in sources]
            out.append(d)
    return out


def qemb(pdir):
    return torch.load(pdir / "qemb.pt", weights_only=False)["emb"]


def to_dev(g, dev):
    return {k: (g[k].to(dev) if k in GT_KEYS else g[k]) for k in g}


# ----------------------------------------------------------------------------- test metrics
def f1(pred, gold):
    pred, gold = set(pred), set(gold)
    tp = len(pred & gold)
    if not tp:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def rec_at(order, gold, ks):
    """Recall@k normalized by min(k, |gold|), so a perfect top-k scores 1; None without gold."""
    gold = set(gold)
    if not gold:
        return {k: None for k in ks}
    return {k: len(gold & set(order[:k])) / min(k, len(gold)) for k in ks}


@torch.no_grad()
def eval_rows(model, g, samples, qe, dev, batch=16):
    """Per-question metrics for any model with ContextGNN's interface (forward, edge_repr, path_q)."""
    model.eval()
    res = []
    for i in range(0, len(samples), batch):
        bs = samples[i:i + batch]
        q = qe[[s["q_idx"] for s in bs]].to(dev).float()
        out = model(g, q)
        for b, s in enumerate(bs):
            nl = out["node_logit"][b]
            eids = edge_region(nl, g).nonzero().squeeze(-1)
            lg = model.edge_repr(out, b, eids, g)[1] if eids.numel() else torch.zeros(0, device=dev)
            r = {"nr": rec_at(nl.argsort(descending=True).tolist(), s["nodes"], (10, 50)),
                 "er": rec_at(eids[lg.argsort(descending=True)].tolist(), s["edges"], (50, 200)),
                 "ans_f1": f1((torch.sigmoid(out["ans_logit"][b]) > 0.5).nonzero().squeeze(-1).tolist(), s["ans"])}
            if s["path"] and len(s["path"]["paths"]) > 1:
                pl = path_logits(model, out, b, g, q, s["path"], dev)
                r["rank"] = int((pl > pl[0]).sum()) + 1
            res.append(r)
    return res


@torch.no_grad()
def knn_rows(g, gfull, samples, qe, dev):
    """Text-kNN (no training): cosine of the question to each verbalized triple "<s> <r> <o>".
    Node score = max over incident triples; path rank = cosine to the verbalized class path.
    gfull is the graph file of retriever.graph (texts, rel_texts), g the prepared tensors."""
    E = g["n_fwd_edges"]
    ei, et = g["edge_index"][:, :E], g["edge_type"][:E]
    T, R = gfull["texts"], gfull["rel_texts"]
    emb = embed([f"{T[s]} {R[r]} {T[o]}"[:400] for s, r, o in zip(ei[0].tolist(), et.tolist(), ei[1].tolist())])
    emb, N = emb.to(dev).float(), g["x"].size(0)
    res = []
    for s in samples:
        q = qe[s["q_idx"]].to(dev).float()
        es = emb @ q
        ns = torch.full((N,), -2.0, device=dev)
        ns.scatter_reduce_(0, ei[0], es, reduce="amax")
        ns.scatter_reduce_(0, ei[1], es, reduce="amax")
        no = ns.argsort(descending=True)
        r = {"nr": rec_at(no.tolist(), s["nodes"], (10, 50)),
             "er": rec_at(es.argsort(descending=True).tolist(), s["edges"], (50, 200)),
             "ans_f1": f1(no[:10].tolist(), s["ans"])}
        if s["path"] and len(s["path"]["paths"]) > 1:
            txt = []
            for nodes, rels in s["path"]["paths"]:
                t = T[nodes[0]].split(".")[0]
                for k, rr in enumerate(rels):
                    t += f" {R[rr]} {T[nodes[k + 1]].split('.')[0]}"
                txt.append(t)
            sc = embed(txt).to(dev).float() @ q
            r["rank"] = int((sc > sc[0]).sum()) + 1
        res.append(r)
    return res


def summarize(rows):
    """Average per-question rows into one metrics dict."""
    def m(key, sub=None):
        v = [r[key][sub] if sub is not None else r[key] for r in rows if key in r]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None
    ranks = [r["rank"] for r in rows if "rank" in r]
    hit = lambda k: float(np.mean([x <= k for x in ranks])) if ranks else None  # noqa: E731
    return {"n_questions": len(rows),
            "node_recall@10": m("nr", 10), "node_recall@50": m("nr", 50),
            "edge_recall@50": m("er", 50), "edge_recall@200": m("er", 200),
            "path_hit@1": hit(1), "path_hit@5": hit(5), "path_hit@10": hit(10),
            "n_path_questions": len(ranks), "answer_f1": m("ans_f1")}
