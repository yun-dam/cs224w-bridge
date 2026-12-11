"""Train the query-template decoder on action-sequence labels (runs/qt/labels) and schemas (runs/qt/schema).

Teacher-forced cross-entropy over the valid actions of every step (weighted by the query weight); a random
phrasing of each query per epoch. Validation on the val buildings of the selected set: action accuracy and
exact match / hit of the gold query signature in a width-5 beam; early stopping (patience) on
em@1 + hit@5 + 1e-3 * act_acc.

python -m retriever.qt_train --name qt_base
python -m retriever.qt_train --name qt_s223 --init runs/checkpoints/qt_base.pt --lr 1.5e-4 --epochs 10 --buildings s223
Output: runs/checkpoints/<name>.pt (best epoch) and <name>.jsonl (log)
"""
import argparse
import json
import random
import time

import torch

from retriever import paths
from retriever import qt_graph as Q
from retriever.qt_model import SC_KEYS, QTModel, beam_decode, question_tokens, sample_loss


def load_buildings(names):
    out = []
    for b in names:
        f, l = paths.qt_schema_path(b), paths.QT_LABEL_DIR / f"{b}.json"
        if not f.exists() or not l.exists():
            continue
        lab = json.loads(l.read_text(encoding="utf-8"))
        if not lab["samples"]:
            continue
        s = torch.load(f, weights_only=False)
        out.append({"b": b, "schema": s, "sc": Q.Schema(s), "samples": lab["samples"], "stratum": lab["stratum"]})
    return out


def to_dev(s, dev):
    return {k: s[k].to(dev) for k in SC_KEYS}


def run_batch(model, bd, sc_t, samples, dev, train, rng=None):
    texts = [(rng.choice(s["questions"]) if (train and rng) else s["questions"][0]) for s in samples]
    qtok, qmask = question_tokens(texts, dev)
    h, e, mem, mask = model.encode(sc_t, qtok, qmask)
    total, correct, steps, n = 0.0, 0, 0, 0
    for i, s in enumerate(samples):
        r = sample_loss(model, bd["sc"], h[i], e[i], mem[i], mask[i], [tuple(a) for a in s["actions"]])
        if r is None:
            continue
        loss, c, k = r
        total = total + s.get("weight", 1.0) * loss
        correct += c; steps += k; n += 1
    return (total / max(n, 1)), correct, steps


@torch.no_grad()
def validate(model, val, dev, max_q=None, width=5):
    model.eval()
    acc_c = acc_n = 0
    em1 = hit5 = n = 0
    per_strat = {}
    for bd in val:
        sc_t = to_dev(bd["schema"], dev)
        samples = bd["samples"][:max_q] if max_q else bd["samples"]
        for i in range(0, len(samples), 16):
            batch = samples[i:i + 16]
            texts = [s["questions"][0] for s in batch]
            qtok, qmask = question_tokens(texts, dev)
            h, e, mem, mask = model.encode(sc_t, qtok, qmask)
            for j, s in enumerate(batch):
                r = sample_loss(model, bd["sc"], h[j], e[j], mem[j], mask[j], [tuple(a) for a in s["actions"]])
                if r is not None:
                    acc_c += r[1]; acc_n += r[2]
                outs = beam_decode(model, bd["sc"], h[j], e[j], mem[j], mask[j], width=width, n_out=5)
                sigs = [str(st.signature(bd["sc"])) for _, st, _ in outs]
                st_ = per_strat.setdefault(bd["stratum"], [0, 0, 0])
                st_[2] += 1; n += 1
                if sigs and sigs[0] == s["sig"]:
                    em1 += 1; st_[0] += 1
                if s["sig"] in sigs:
                    hit5 += 1; st_[1] += 1
    model.train()
    r = {"act_acc": acc_c / max(acc_n, 1), "em@1": em1 / max(n, 1), "hit@5": hit5 / max(n, 1), "n_val": n}
    for k, (a, b, c) in per_strat.items():
        r[f"{k}_em@1"], r[f"{k}_hit@5"], r[f"{k}_n"] = a / max(c, 1), b / max(c, 1), c
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--buildings", nargs="*", help="restrict train / val buildings to these buildings or groups")
    ap.add_argument("--val-max-q", type=int, help="limit the validation questions per building (smoke tests)")
    ap.add_argument("--max-steps", type=int, help="limit the steps per epoch (smoke tests)")
    ap.add_argument("--init", help="checkpoint to start from")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_names, va_names = paths.buildings()["train"], paths.buildings()["val"]
    if args.buildings:
        keep = set(paths.expand(args.buildings))
        tr_names = [b for b in tr_names if b in keep]
        va_names = [b for b in va_names if b in keep]
    train = load_buildings(tr_names)
    val = load_buildings(va_names)
    model = QTModel(args.d, args.layers, args.dec_layers, args.heads, dropout=args.dropout).to(dev)
    if args.init:
        sd = torch.load(args.init, map_location=dev, weights_only=False)["state"]
        model.load_state_dict(sd)
        print("initialised from", args.init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    paths.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(paths.CKPT_DIR / f"{args.name}.jsonl", "a")
    n_tr = sum(len(b["samples"]) for b in train)
    cfg = vars(args) | {"n_train_bldg": len(train), "n_val_bldg": len(val), "n_train_samples": n_tr,
                        "n_params": sum(p.numel() for p in model.parameters())}
    print(json.dumps({"config": cfg}), flush=True)
    logf.write(json.dumps({"config": cfg}) + "\n"); logf.flush()
    batches = [(gi, i) for gi, g in enumerate(train) for i in range(0, len(g["samples"]), args.batch)]
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(1, args.epochs + 1):
        rng = random.Random(args.seed + ep)
        for g in train:
            rng.shuffle(g["samples"])
        rng.shuffle(batches)
        agg, corr, steps, n = 0.0, 0, 0, 0
        cache = {}
        for step, (gi, i) in enumerate(batches):
            if args.max_steps and step >= args.max_steps:
                break
            if gi not in cache:
                cache = {gi: to_dev(train[gi]["schema"], dev)}
            batch = train[gi]["samples"][i:i + args.batch]
            if not batch:
                continue
            loss, c, k = run_batch(model, train[gi], cache[gi], batch, dev, True, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            agg += loss.item(); corr += c; steps += k; n += 1
            if step % 100 == 0:
                print(f"ep{ep} step{step}/{len(batches)} loss={loss.item():.3f} acc={corr / max(steps, 1):.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        ev = validate(model, val, dev, args.val_max_q)
        rec = {"epoch": ep, "train": {"loss": agg / max(n, 1), "act_acc": corr / max(steps, 1)}, "val": ev,
               "elapsed_s": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        score = ev["em@1"] + ev["hit@5"] + 1e-3 * ev["act_acc"]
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
