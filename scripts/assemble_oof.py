"""Assemble out-of-fold teacher predictions from K fold runs of scripts/train_local.py (each run's preds.npz covers every study).
A pool study gets the prediction of the ONE fold model that did not train on it (fold assignment recomputed with the exact rule
train_local.py uses); gold studies and anything outside the pool (never trained on by any fold) get the mean over all folds.
usage: python scripts/assemble_oof.py <out.npz> <run_fold0_dir> ... <run_foldK-1_dir> [--seed 0]
Prints OOF quality: macro AUC vs gold-58 and vs the weak labels on the pool."""
import sys, json, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_local import LABELS, macro_auc

args = [a for a in sys.argv[1:] if not a.startswith("--")]; seed = 0
if "--seed" in sys.argv: seed = int(sys.argv[sys.argv.index("--seed") + 1])
out, runs = args[0], args[1:]; K = len(runs)
cfgs = [json.load(open(os.path.join(r, "results.json")))["args"] for r in runs]
folds = [c["fold"] for c in cfgs]; assert sorted(folds) == list(range(K)) and all(c["folds"] == K for c in cfgs), folds
assert all(not c["holdgold"] and not c["final"] for c in cfgs), "fold runs only"
cache, weakf, goldf, band = cfgs[0]["cache"], cfgs[0]["weak"], cfgs[0]["gold"], cfgs[0]["mask_band"]

studies = pd.read_csv(os.path.join(cache, "index.csv")).StudyInstanceUID.tolist(); sidx = {s: i for i, s in enumerate(studies)}
weak = pd.read_csv(weakf).set_index("StudyInstanceUID")[LABELS]; gold = pd.read_csv(goldf).set_index("StudyInstanceUID")[LABELS]
weak = weak[weak.index.isin(sidx)]; gold = gold[gold.index.isin(sidx)]
pool = weak.index[~weak.index.isin(gold.index)]
fold_of = np.random.default_rng(seed).integers(0, K, len(pool))         # identical rule to train_local.py

P = {}
for r, c in zip(runs, cfgs):
    z = np.load(os.path.join(r, "preds.npz")); assert list(z["studies"]) == studies; P[c["fold"]] = z["P"]
oof = np.mean([P[k] for k in range(K)], 0)                               # default: all-fold mean (gold, non-pool)
for k in range(K):
    rows = [sidx[s] for s in pool[fold_of == k]]; oof[rows] = P[k][rows]
np.savez(out, studies=np.array(studies), P=oof.astype(np.float32))

Yp = weak.loc[pool].values; Wp = (np.abs(Yp - 0.5) >= band).astype(np.float32)
print(f"wrote {out}: {len(studies)} studies, K={K}")
print(f"  OOF vs weak labels on pool ({len(pool)}): {macro_auc(Yp, oof[[sidx[s] for s in pool]], Wp):.4f}")
print(f"  fold-mean vs gold-58:                 {macro_auc(gold.values, oof[[sidx[s] for s in gold.index]]):.4f}")
