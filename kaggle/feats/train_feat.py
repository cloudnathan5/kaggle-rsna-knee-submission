"""Heads on frozen backbone features: logistic regression reference and a WNN (tuple) head on thermometer-encoded features.
Bundled after train_wnn.py by build_and_push.py (uses its macro_auc / per_label_auc / fit_sgd / fit_nb / compute_addresses / LABELS).
"""
import argparse, glob, os, json, time
import numpy as np, pandas as pd


def study_vectors(feats, pool):
    """feats [n, slots, depth, C] float16 -> [n, F] float32. pool: 'meanmax' per slot, or 'mean'."""
    f = feats.astype(np.float32)
    if pool == "mean": return f.mean(2).reshape(len(f), -1)
    if pool == "meanmaxstd": return np.concatenate([f.mean(2), f.max(2), f.std(2)], -1).reshape(len(f), -1)
    return np.concatenate([f.mean(2), f.max(2)], -1).reshape(len(f), -1)


def thermometer(X, T, lo=None, hi=None):
    """Per-feature quantile thermometer: bit t = X > q_t. Returns packed bits [n, bytes], n_bits, and the thresholds [T, F]."""
    if lo is None:
        qs = np.quantile(X, np.linspace(0, 1, T + 2)[1:-1], axis=0)               # T, F
    else: qs = lo
    bits = (X[:, None, :] > qs[None]).transpose(0, 2, 1).reshape(len(X), -1)     # n, F*T  (feature-major, T bits per feature)
    return np.packbits(bits, axis=1), bits.shape[1], qs


def feat_mapping(n_neurons, n_bits_per, F, T, seed, local=True):
    """Each neuron reads n bits: either from n random features (1 random level each) or fully random bits."""
    rng = np.random.default_rng(seed)
    if local:
        feats = np.stack([rng.choice(F, n_bits_per, replace=False) for _ in range(n_neurons)])
        levels = rng.integers(0, T, (n_neurons, n_bits_per))
        return (feats * T + levels).astype(np.int64)
    return np.stack([rng.choice(F * T, n_bits_per, replace=False) for _ in range(n_neurons)]).astype(np.int64)


def main_feat(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--weak", required=True); ap.add_argument("--gold", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--pool", default="meanmax"); ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--neurons", type=int, default=20000); ap.add_argument("--nbits", type=int, default=8)
    ap.add_argument("--model", default="all", choices=["lr", "nb", "sgd", "all"]); ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--nfold_run", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mask_band", type=float, default=0.1); ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--final", action="store_true", help="train WNN head on all labelled studies and export head.npz")
    args = ap.parse_args(argv); os.makedirs(args.out, exist_ok=True)

    ff = sorted(glob.glob(os.path.join(args.feats, "**", "feats_*.npy"), recursive=True))[0]
    gpath = os.path.join(os.path.dirname(ff), "geometry.json"); geometry = json.load(open(gpath)) if os.path.exists(gpath) else None
    log("geometry", geometry)
    feats = np.load(ff, mmap_mode="r"); studies = pd.read_csv(os.path.join(os.path.dirname(ff), "studies.csv"))["StudyInstanceUID"].tolist()
    log(f"feats {ff} {feats.shape}")
    X = study_vectors(np.asarray(feats), args.pool); log(f"study vectors {X.shape}")
    weak = pd.read_csv(args.weak).set_index("StudyInstanceUID")[LABELS]; gold = pd.read_csv(args.gold).set_index("StudyInstanceUID")[LABELS]
    sidx = {s: i for i, s in enumerate(studies)}; weak = weak[weak.index.isin(sidx)]; gold = gold[gold.index.isin(sidx)]
    gold_rows = np.array([sidx[s] for s in gold.index], dtype=np.int64); train_pool = weak.index[~weak.index.isin(gold.index)]
    Y = weak.loc[train_pool].values.astype(np.float32); W = (np.abs(Y - 0.5) >= args.mask_band).astype(np.float32); rows = np.array([sidx[s] for s in train_pool])
    if args.final:
        rows_all = np.concatenate([rows, gold_rows]); Yall = np.concatenate([Y, gold.values.astype(np.float32)]); Wall = np.concatenate([W, np.ones((len(gold_rows), 12), np.float32)])
        packed, n_bits, qs = thermometer(X[rows_all], args.T); mapping = feat_mapping(args.neurons, args.nbits, X.shape[1], args.T, args.seed)
        addr = compute_addresses(packed, mapping); n_addr = 1 << args.nbits
        log(f"FINAL head: {len(rows_all)} studies, {args.epochs} epochs")
        predict, hist = fit_sgd(addr, Yall, Wall, n_addr, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed)
        table = predict.emb.weight.detach().numpy().reshape(args.neurons, n_addr, 12).astype(np.float16)
        cfg = dict(pool=args.pool, T=args.T, neurons=args.neurons, nbits=args.nbits, seed=args.seed, F=int(X.shape[1]), feats_file=os.path.basename(ff), depth=int(feats.shape[2]), geometry=geometry)
        np.savez(os.path.join(args.out, "head.npz"), config=json.dumps(cfg), qs=qs.astype(np.float32), mapping=mapping, table=table, bias=predict.bias.detach().numpy())
        log(f"saved head.npz table {table.shape}"); json.dump({"args": vars(args), "hist": hist}, open(os.path.join(args.out, "results.json"), "w"), indent=1)
        return

    rng = np.random.default_rng(args.seed); fold_of = rng.integers(0, args.folds, len(rows))
    results = {"args": vars(args), "folds": []}
    oof = {m: np.full((len(rows), 12), np.nan, np.float32) for m in ("lr", "nb", "sgd", "cnn")}; oof_gold = {m: [] for m in oof}
    def keep(m, f, Pva, Pg): oof[m][fold_of == f] = Pva; oof_gold[m].append(Pg)
    for f in range(min(args.folds, args.nfold_run)):
        tr, va = rows[fold_of != f], rows[fold_of == f]; Ytr, Wtr, Yva, Wva = Y[fold_of != f], W[fold_of != f], Y[fold_of == f], W[fold_of == f]
        rec = {"fold": f, "n_train": int(len(tr)), "n_val": int(len(va))}
        # The fine-tuned backbone's OWN linear classifier, scored on the same folds so its logits can be
        # blended with the WNN head's. head = Sequential(Dropout, Linear), so at eval it is just X @ W.T + b
        # on the identical pooled vector -- no forward pass needed, the features are already extracted.
        ftp = sorted(glob.glob(os.path.join(args.feats, "**", "finetune_full.pt"), recursive=True))
        if ftp:
            import torch
            sd = torch.load(ftp[0], map_location="cpu")
            Wc = sd["head.1.weight"].float().numpy(); bc = sd["head.1.bias"].float().numpy()
            if Wc.shape[1] != X.shape[1]:
                log(f"CNN head expects {Wc.shape[1]}-d features but X is {X.shape[1]}-d ({ftp[0]}) -- skipping")
            else:
                Pva = (X[va] @ Wc.T + bc).astype(np.float32); Pg = (X[gold_rows] @ Wc.T + bc).astype(np.float32)
                keep("cnn", f, Pva, Pg)
                rec["cnn"] = dict(val_auc=macro_auc(Yva, Pva, Wva), gold_auc=macro_auc(gold.values, Pg),
                                  val_per_label=per_label_auc(Yva, Pva, Wva), gold_per_label=per_label_auc(gold.values, Pg))
                log("CNN", json.dumps({k: v for k, v in rec["cnn"].items() if "per_label" not in k}))
        if args.model in ("lr", "all"):
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(X[tr]); Xtr, Xva, Xg = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[gold_rows])
            Pva = np.zeros((len(va), 12), np.float32); Pg = np.zeros((len(gold_rows), 12), np.float32); t0 = time.time()
            for c in range(12):
                m = Wtr[:, c] > 0; yb = (Ytr[m, c] >= 0.5).astype(int)
                clf = LogisticRegression(C=args.C, max_iter=2000).fit(Xtr[m], yb, sample_weight=np.abs(Ytr[m, c] - 0.5) * 2)
                Pva[:, c] = clf.decision_function(Xva); Pg[:, c] = clf.decision_function(Xg)
            keep("lr", f, Pva, Pg)
            rec["lr"] = dict(fit_s=round(time.time() - t0, 1), val_auc=macro_auc(Yva, Pva, Wva), gold_auc=macro_auc(gold.values, Pg),
                             val_per_label=per_label_auc(Yva, Pva, Wva), gold_per_label=per_label_auc(gold.values, Pg))
            log("LR", json.dumps({k: v for k, v in rec["lr"].items() if "per_label" not in k}))
        if args.model in ("nb", "sgd", "all"):
            packed_tr, n_bits, qs = thermometer(X[tr], args.T)
            packed_va, _, _ = thermometer(X[va], args.T, lo=qs); packed_g, _, _ = thermometer(X[gold_rows], args.T, lo=qs)
            mapping = feat_mapping(args.neurons, args.nbits, X.shape[1], args.T, args.seed)
            atr, ava, ag = compute_addresses(packed_tr, mapping), compute_addresses(packed_va, mapping), compute_addresses(packed_g, mapping)
            n_addr = 1 << args.nbits
            if args.model in ("nb", "all"):
                table = fit_nb(atr, Ytr, Wtr, n_addr); Pva, Pg = predict_nb(table, ava), predict_nb(table, ag); keep("nb", f, Pva, Pg)
                rec["nb"] = dict(val_auc=macro_auc(Yva, Pva, Wva), gold_auc=macro_auc(gold.values, Pg), val_per_label=per_label_auc(Yva, Pva, Wva), gold_per_label=per_label_auc(gold.values, Pg))
                log("NB", json.dumps({k: v for k, v in rec["nb"].items() if "per_label" not in k}))
            if args.model in ("sgd", "all"):
                predict, hist = fit_sgd(atr, Ytr, Wtr, n_addr, ava, Yva, Wva, args.epochs, args.lr, args.batch, args.seed, gold=(ag, gold.values.astype(np.float32)))
                Pva, Pg = predict(ava), predict(ag); keep("sgd", f, Pva, Pg)
                rec["sgd"] = dict(hist=hist, val_auc=macro_auc(Yva, Pva, Wva), gold_auc=macro_auc(gold.values, Pg), val_per_label=per_label_auc(Yva, Pva, Wva), gold_per_label=per_label_auc(gold.values, Pg))
        results["folds"].append(rec); json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)
        np.savez(os.path.join(args.out, "oof.npz"), studies=np.array(train_pool), fold_of=fold_of, Y=Y, W=W, gold_studies=np.array(gold.index), Y_gold=gold.values,
                 **{f"oof_{m}": oof[m] for m in oof}, **{f"gold_{m}": (np.mean(oof_gold[m], 0) if oof_gold[m] else np.zeros((len(gold_rows), 12))) for m in oof})
    log("DONE", json.dumps([{k: (v.get("val_auc") if isinstance(v, dict) else v) for k, v in r.items() if k in ("fold", "lr", "nb", "sgd")} for r in results["folds"]]))
