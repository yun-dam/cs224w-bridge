"""Train NBFNet-QC (ContextGNN) or a comparison model on Build2SPARQL with one shared loop (Table 3).

The loss and validation are retriever.train.batch_loss / eval_paths: batches of 16 same-building questions,
AdamW, gradient clipping at 1.0, early stopping on val path Hit@10 + 1e-3 * node R@50 (patience 3).
Table 3 trains on the Build2SPARQL questions only (--sources b2s, the default).

python blog/code/experiments/train_baseline.py --name contextgnn    --encoder contextgnn
python blog/code/experiments/train_baseline.py --name compgcn_l2    --encoder compgcn --layers 2
python blog/code/experiments/train_baseline.py --name compgcn_l6    --encoder compgcn --layers 6
python blog/code/experiments/train_baseline.py --name gcn_norel_l6  --encoder gcn --layers 6
python blog/code/experiments/train_baseline.py --name mlp_text      --encoder mlp
python blog/code/experiments/train_baseline.py --name compgcn_qc_l6 --encoder compgcn_qc --layers 6
Output: runs/ckpt_exp/<name>.pt and <name>.jsonl
"""
import argparse
import json
import random
import time

import torch

import harness as X  # first: puts the repository root on sys.path
import encoders
from retriever.train import batch_loss, eval_paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--encoder", default="compgcn", choices=["contextgnn", "compgcn", "compgcn_qc", "gcn", "mlp"])
    ap.add_argument("--prep", default="brick", help="prepared samples: name under runs/prep or a path")
    ap.add_argument("--sources", nargs="*", default=["b2s"], help="sample sources to train on")
    ap.add_argument("--comp", default="mult", choices=["mult", "sub"])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2, help="entity layers of the baselines and CompGCN-QC")
    ap.add_argument("--ent-layers", type=int, default=6, help="ContextGNN entity layers")
    ap.add_argument("--rel-layers", type=int, default=6, help="relation-graph layers (ContextGNN, CompGCN-QC)")
    ap.add_argument("--deg-norm", action="store_true")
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
    ap.add_argument("--buildings-limit", type=int, help="first n train / val buildings (smoke tests)")
    ap.add_argument("--max-steps", type=int, help="steps per epoch (smoke tests)")
    ap.add_argument("--val-max-q", type=int, help="validation questions per building (smoke tests)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    X.seed_all(args.seed)
    dev = torch.device(args.device)
    pdir, sp = X.prep_dir(args.prep), X.split()
    train = X.load(pdir, sp["train"], args.sources, args.buildings_limit)
    val = X.load(pdir, sp["val"], args.sources, args.buildings_limit)
    qe = X.qemb(pdir)
    model = encoders.build(vars(args)).to(dev)
    cfg = vars(args) | {"n_train_bldg": len(train), "n_val_bldg": len(val),
                        "params": sum(p.numel() for p in model.parameters())}
    print(f"{args.name}: {args.encoder} params={cfg['params']:,} train={len(train)} val={len(val)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    X.CKPT.mkdir(parents=True, exist_ok=True)
    logf = open(X.CKPT / f"{args.name}.jsonl", "w")
    logf.write(json.dumps({"config": cfg}) + "\n"); logf.flush()
    batches = [(gi, i) for gi, g in enumerate(train) for i in range(0, len(g["samples"]), args.batch)]
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(1, args.epochs + 1):
        rng = random.Random(args.seed + ep)
        for g in train:
            rng.shuffle(g["samples"])
        rng.shuffle(batches)
        agg, n, cache = {"node": 0, "edge": 0, "path": 0, "ans": 0, "total": 0}, 0, {}
        model.train()
        for step, (gi, i) in enumerate(batches):
            if args.max_steps and step >= args.max_steps:
                break
            if gi not in cache:
                cache = {gi: X.to_dev(train[gi], dev)}
            batch = train[gi]["samples"][i:i + args.batch]
            if not batch:
                continue
            loss, parts, _ = batch_loss(model, cache[gi], batch, qe, args, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            n += 1
            agg["total"] += float(loss.detach())
            for k in parts:
                agg[k] += parts[k]
            if step % 200 == 0:
                print(f"ep{ep} step{step}/{len(batches)} loss={loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        ev = eval_paths(model, [X.to_dev(g, dev) | {"samples": g["samples"]} for g in val], qe, args, dev)
        rec = {"epoch": ep, "train": {k: v / max(n, 1) for k, v in agg.items()}, "val": ev,
               "elapsed_s": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        score = ev["path_hit@10"] + 1e-3 * ev["node_recall@50"]
        if score > best:
            best, bad = score, 0
            torch.save({"state": model.state_dict(), "config": cfg, "epoch": ep, "val": ev}, X.CKPT / f"{args.name}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break
    logf.write(json.dumps({"done": True, "best_score": best, "elapsed_s": round(time.time() - t0, 1)}) + "\n")
    logf.close()


if __name__ == "__main__":
    main()
