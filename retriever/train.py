"""Train the NBFNet-QC retriever on prepared samples (runs/prep/<prep>).

Loss per question (weighted by the query weight):
  node BCE + edge BCE + lambda_path * path InfoNCE + 0.5 * answer BCE
  node / answer BCE with positive weighting; edge BCE on the gold edges and up to 2048 negatives from the 3-hop
  region around the 64 highest-scoring nodes; path InfoNCE ranks the gold class path against up to 16 siblings
  (a path is the sum over its steps of the mean sigmoid-gated edge representation, compared with W q).
Batches hold 16 questions of one building; AdamW, gradient clipping at 1.0.

Validation on the val buildings of the selected set; early stopping (patience) on
  path_hit@10 (Build2SPARQL) + synth_ans_f1 (synthetic) + long_path_hit@10 (queries with >= 4 hops)
  + 1e-3 * node_recall@50.

python -m retriever.train --prep brick --name gnn_base
python -m retriever.train --prep brick --name gnn_brick --init runs/checkpoints/gnn_base.pt --lr 2e-4 --buildings brick
Output: runs/checkpoints/<name>.pt (best epoch) and <name>.jsonl (log)
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph

from retriever import paths
from retriever.model import ContextGNN

GT_KEYS = ["x", "edge_index", "edge_type", "rel_x", "rel_graph", "rel_graph_type"]


def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_dev(g, dev):
    return {k: (g[k].to(dev) if k in GT_KEYS else g[k]) for k in g}


def load_buildings(prep_dir, names):
    out = []
    for b in names:
        f = prep_dir / f"{b}.pt"
        if f.exists():
            out.append(torch.load(f, weights_only=False))
    return out


def subset(graphs, pred):
    return [dict(g, samples=[s for s in g["samples"] if pred(s)]) for g in graphs]


# ----------------------------------------------------------------------------- losses
def bce_pw(logit, target, mask=None, max_pw=50.0):
    if mask is not None:
        logit, target = logit[mask], target[mask]
    pos = target.sum()
    if pos == 0:
        return logit.sum() * 0
    pw = ((target.numel() - pos) / pos).clamp(1.0, max_pw)
    return F.binary_cross_entropy_with_logits(logit, target, pos_weight=pw)


def edge_region(out_b, g, n_top=64, hops=3):
    top = out_b.topk(min(n_top, out_b.numel())).indices
    _, _, _, emask = k_hop_subgraph(top, hops, g["edge_index"], num_nodes=g["x"].size(0))
    E = g["n_fwd_edges"]
    return emask[:E] | emask[E:]


def path_logits(model, out, b, g, q, path, dev):
    """InfoNCE logits over [gold, siblings]: cos(W q, sum over steps of mean(sigmoid(s_e) * rep_e)) / 0.1."""
    eids, step_of, path_of_step = [], [], []
    n_steps = 0
    for pi, pe in enumerate(path["edges"]):
        for es in pe:
            eids += es
            step_of += [n_steps] * len(es)
            path_of_step.append(pi)
            n_steps += 1
    e = torch.tensor(eids, device=dev)
    rep, lg = model.edge_repr(out, b, e, g)
    v = torch.sigmoid(lg).unsqueeze(-1) * rep
    so = torch.tensor(step_of, device=dev)
    step = torch.zeros(n_steps, v.size(1), device=dev).index_add_(0, so, v)
    cnt = torch.zeros(n_steps, device=dev).index_add_(0, so, torch.ones_like(lg)).clamp(min=1)
    step = step / cnt.unsqueeze(-1)
    P = torch.zeros(len(path["edges"]), v.size(1), device=dev).index_add_(
        0, torch.tensor(path_of_step, device=dev), step)
    P = F.normalize(P, dim=-1)
    qv = F.normalize(model.path_q(q[b]), dim=-1)
    return P @ qv / 0.1


def batch_loss(model, g, batch, qemb, args, dev, train=True):
    q = qemb[[s["q_idx"] for s in batch]].to(dev).float()
    out = model(g, q)
    N, E = g["x"].size(0), g["n_fwd_edges"]
    losses = {"node": 0.0, "edge": 0.0, "path": 0.0, "ans": 0.0}
    total = 0.0
    for b, s in enumerate(batch):
        w = s["weight"]
        yn = torch.zeros(N, device=dev); yn[s["nodes"]] = 1
        ya = torch.zeros(N, device=dev); ya[s["ans"]] = 1
        ln = bce_pw(out["node_logit"][b], yn)
        la = bce_pw(out["ans_logit"][b], ya)
        with torch.no_grad():
            reg = edge_region(out["node_logit"][b].detach(), g)
        ye = torch.zeros(E, dtype=torch.bool, device=dev)
        if s["edges"]:
            ye[s["edges"]] = True
        neg = (reg & ~ye).nonzero().squeeze(-1)
        if neg.numel() > args.max_neg_edges:
            neg = neg[torch.randperm(neg.numel(), device=dev)[: args.max_neg_edges]]
        pos = ye.nonzero().squeeze(-1)
        if pos.numel() > args.max_neg_edges:
            pos = pos[torch.randperm(pos.numel(), device=dev)[: args.max_neg_edges]]
        eids = torch.cat([pos, neg])
        le = torch.zeros((), device=dev)
        if eids.numel() and pos.numel():
            _, lg = model.edge_repr(out, b, eids, g)
            tgt = torch.cat([torch.ones(pos.numel(), device=dev), torch.zeros(neg.numel(), device=dev)])
            le = bce_pw(lg, tgt)
        lp = torch.zeros((), device=dev)
        if args.lambda_path > 0 and s["path"] is not None and len(s["path"]["paths"]) > 1:
            pth = s["path"]
            if train:
                k = min(len(pth["paths"]) - 1, args.n_siblings)
                pth = {"paths": pth["paths"][: k + 1], "edges": pth["edges"][: k + 1]}
            lgts = path_logits(model, out, b, g, q, pth, dev)
            lp = F.cross_entropy(lgts.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev))
        l = ln + le + args.lambda_path * lp + 0.5 * la
        total = total + w * l
        for k_, v in zip(losses, (ln, le, lp, la)):
            losses[k_] += float(v.detach() if torch.is_tensor(v) else v) / len(batch)
    return total / len(batch), losses, out


# ----------------------------------------------------------------------------- validation
@torch.no_grad()
def eval_paths(model, graphs, qemb, args, dev):
    """Gold-path Hit@{1,5,10} among [gold + up to 63 siblings]; node recall@{10,50}."""
    model.eval()
    hits = {1: [], 5: [], 10: []}
    nrec = {10: [], 50: []}
    for g0 in graphs:
        g = to_dev(g0, dev)
        ss = g0["samples"][:args.val_max_q] if args.val_max_q else g0["samples"]
        for i in range(0, len(ss), args.batch):
            batch = ss[i:i + args.batch]
            q = qemb[[s["q_idx"] for s in batch]].to(dev).float()
            out = model(g, q)
            for b, s in enumerate(batch):
                top = out["node_logit"][b].topk(min(50, g["x"].size(0))).indices.tolist()
                Y = set(s["nodes"])
                for k in nrec:
                    nrec[k].append(len(Y & set(top[:k])) / min(k, len(Y)))
                if s["path"] is not None and len(s["path"]["paths"]) > 1:
                    lg = path_logits(model, out, b, g, q, s["path"], dev)
                    rank = int((lg > lg[0]).sum()) + 1
                    for k in hits:
                        hits[k].append(float(rank <= k))
    model.train()
    r = {f"path_hit@{k}": float(np.mean(v)) if v else 0.0 for k, v in hits.items()}
    r.update({f"node_recall@{k}": float(np.mean(v)) if v else 0.0 for k, v in nrec.items()})
    r["n_path_q"] = len(hits[10])
    return r


@torch.no_grad()
def eval_answers(model, graphs, qemb, args, dev, prefix):
    """Answer F1 of the top-|Y_ans| answer nodes, F1 at threshold 0.5, and the share of answer columns
    (literal columns separately) with a gold node among the top-20 answer nodes."""
    model.eval()
    m = {"ans_f1": [], "ans_f1@0.5": [], "col_hit@20": [], "litcol_hit@20": []}
    for g0 in graphs:
        ss = [s for s in g0["samples"] if s["ans"]]
        if args.val_max_q:
            ss = ss[:args.val_max_q]
        if not ss:
            continue
        g = to_dev(g0, dev)
        N = g["x"].size(0)
        for i in range(0, len(ss), args.batch):
            batch = ss[i:i + args.batch]
            q = qemb[[s["q_idx"] for s in batch]].to(dev).float()
            out = model(g, q)
            for b, s in enumerate(batch):
                al = out["ans_logit"][b]
                Y = set(s["ans"])
                top = set(al.topk(min(len(Y), N)).indices.tolist())
                m["ans_f1"].append(len(top & Y) / len(Y))
                pred = set((al > 0).nonzero().squeeze(-1).tolist())
                tp = len(pred & Y)
                m["ans_f1@0.5"].append(2 * tp / (len(pred) + len(Y)) if (pred or Y) else 0.0)
                t20 = set(al.topk(min(20, N)).indices.tolist())
                for ci, col in enumerate(s["cols"]):
                    if not col:
                        continue
                    h = float(bool(t20 & set(col)))
                    m["col_hit@20"].append(h)
                    if ci in s.get("lit_cols", []):
                        m["litcol_hit@20"].append(h)
    model.train()
    r = {f"{prefix}_{k}": float(np.mean(v)) if v else 0.0 for k, v in m.items()}
    r[f"n_{prefix}_q"] = len(m["ans_f1"])
    return r


def validate(model, val, qemb, args, dev):
    ev = eval_paths(model, subset(val, lambda s: s["source"] == "b2s"), qemb, args, dev)
    ev.update(eval_answers(model, subset(val, lambda s: s["source"] == "synth"), qemb, args, dev, "synth"))
    ev.update(eval_answers(model, subset(val, lambda s: s["source"] == "synth_long"), qemb, args, dev, "long"))
    lp = eval_paths(model, subset(val, lambda s: s.get("n_hops", 0) >= 4 and s["path"] is not None), qemb, args, dev)
    ev.update({"long_" + k: v for k, v in lp.items() if k.startswith("path_hit") or k == "n_path_q"})
    return ev


def selection_score(ev):
    return ev["path_hit@10"] + ev["synth_ans_f1"] + ev["long_path_hit@10"] + 1e-3 * ev["node_recall@50"]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prep", required=True, help="prepared sample directory under runs/prep (brick or s223)")
    ap.add_argument("--buildings", nargs="*", help="restrict train / val buildings to these buildings or groups")
    ap.add_argument("--init", help="checkpoint to start from")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--ent-layers", type=int, default=6)
    ap.add_argument("--rel-layers", type=int, default=6)
    ap.add_argument("--deg-norm", action="store_true", help="source-degree normalised entity messages")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lambda-path", type=float, default=0.5)
    ap.add_argument("--n-siblings", type=int, default=16)
    ap.add_argument("--max-neg-edges", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, help="limit the steps per epoch (smoke tests)")
    ap.add_argument("--val-max-q", type=int, help="limit the validation questions per building (smoke tests)")
    args = ap.parse_args()
    seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prep_dir = paths.PREP_DIR / args.prep
    tr_names, va_names = paths.buildings()["train"], paths.buildings()["val"]
    if args.buildings:
        keep = set(paths.expand(args.buildings))
        tr_names = [b for b in tr_names if b in keep]
        va_names = [b for b in va_names if b in keep]
    train = load_buildings(prep_dir, tr_names)
    val = load_buildings(prep_dir, va_names)
    qemb = torch.load(prep_dir / "qemb.pt", weights_only=False)["emb"]
    model = ContextGNN(d=args.d, rel_layers=args.rel_layers, ent_layers=args.ent_layers, dropout=args.dropout,
                       deg_norm=args.deg_norm).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["state"])
        print("initialised from", args.init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    paths.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(paths.CKPT_DIR / f"{args.name}.jsonl", "a")
    n_tr = {src: sum(1 for g in train for s in g["samples"] if s["source"] == src) for src in ("b2s", "synth", "synth_long")}
    cfg = vars(args) | {"buildings": tr_names + va_names, "n_train_bldg": len(train), "n_val_bldg": len(val),
                        "n_train_samples": n_tr}
    print(json.dumps({"config": cfg}), flush=True)
    logf.write(json.dumps({"config": cfg}) + "\n"); logf.flush()
    batches = [(gi, i) for gi, g in enumerate(train) for i in range(0, len(g["samples"]), args.batch)]
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(1, args.epochs + 1):
        rng = random.Random(args.seed + ep)
        for g in train:
            rng.shuffle(g["samples"])
        rng.shuffle(batches)
        agg, n = {"node": 0, "edge": 0, "path": 0, "ans": 0, "total": 0}, 0
        cache = {}
        for step, (gi, i) in enumerate(batches):
            if args.max_steps and step >= args.max_steps:
                break
            if gi not in cache:
                cache = {gi: to_dev(train[gi], dev)}
            g = cache[gi]
            batch = train[gi]["samples"][i:i + args.batch]
            if not batch:
                continue
            loss, parts, _ = batch_loss(model, g, batch, qemb, args, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n += 1
            agg["total"] += loss.item()
            for k in parts:
                agg[k] += parts[k]
            if step % 200 == 0:
                print(f"ep{ep} step{step}/{len(batches)} loss={loss.item():.3f} {parts} {time.time() - t0:.0f}s", flush=True)
        tr = {k: v / max(n, 1) for k, v in agg.items()}
        ev = validate(model, val, qemb, args, dev)
        rec = {"epoch": ep, "train": tr, "val": ev, "elapsed_s": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        score = selection_score(ev)
        if score > best:
            best, bad = score, 0
            torch.save({"state": model.state_dict(), "config": cfg, "epoch": ep, "val": ev},
                       paths.CKPT_DIR / f"{args.name}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break
    logf.write(json.dumps({"done": True, "best_score": best, "elapsed_s": round(time.time() - t0, 1)}) + "\n")
    logf.close()


if __name__ == "__main__":
    main()
