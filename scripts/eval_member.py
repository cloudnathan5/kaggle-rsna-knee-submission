"""Cheap proxy for "does this candidate improve the teacher?": score a single fold-k run of scripts/train_local.py on its held-out
fold, alone and as an extra member of the existing teacher ensemble (logit mean), with a study-level bootstrap CI on the gain.
The existing members' rows for fold k come from their OOF npz (= their own fold-k models), so every number here is leak-free.
usage: python scripts/eval_member.py <candidate_run_dir> [--base .work/runs/oof_b0.npz,.work/runs/oof_v2s.npz,.work/runs/oof_cnxt.npz] [--boot 1000]"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_local import LABELS, macro_auc

run = sys.argv[1]; opt = dict(zip(sys.argv[2::2], sys.argv[3::2]))
base = opt.get("--base", ".work/runs/oof_b0.npz,.work/runs/oof_v2s.npz,.work/runs/oof_cnxt.npz").split(","); B = int(opt.get("--boot", 1000))
cfg = json.load(open(os.path.join(run, "results.json")))["args"]; assert not cfg["final"] and not cfg["holdgold"], "needs a fold run"
k, K, seed = cfg["fold"], cfg["folds"], cfg["seed"]
studies = pd.read_csv(os.path.join(cfg["cache"], "index.csv")).StudyInstanceUID.tolist(); sidx = {s: i for i, s in enumerate(studies)}
weak = pd.read_csv(cfg["weak"]).set_index("StudyInstanceUID")[LABELS]; gold = pd.read_csv(cfg["gold"]).set_index("StudyInstanceUID")[LABELS]
weak = weak[weak.index.isin(sidx)]; gold = gold[gold.index.isin(sidx)]
pool = weak.index[~weak.index.isin(gold.index)]
fold_of = np.random.default_rng(seed).integers(0, K, len(pool))        # identical rule to train_local.py
va = pool[fold_of == k]; rows = np.array([sidx[s] for s in va])
Y = weak.loc[va].values; W = (np.abs(Y - 0.5) >= cfg["mask_band"]).astype(np.float32)

def load(p):
    z = np.load(p); assert list(z["studies"]) == studies, p; return z["P"].astype(np.float64)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
L = {os.path.basename(p): logit(load(p)[rows]) for p in base}; cand = logit(load(os.path.join(run, "preds.npz"))[rows])
e0 = np.mean(list(L.values()), 0); e1 = (e0 * len(L) + cand) / (len(L) + 1)
print(f"{run}: fold {k}, {len(va)} val studies ({W.mean():.3f} supervised cells)")
for name, l in L.items(): print(f"  {name:22s} {macro_auc(Y, l, W):.4f}")
print(f"  {'candidate':22s} {macro_auc(Y, cand, W):.4f}")
a0, a1 = macro_auc(Y, e0, W), macro_auc(Y, e1, W)
print(f"  ensemble base ({len(L)})      {a0:.4f}\n  ensemble + candidate   {a1:.4f}   gain {a1 - a0:+.4f}")
rng = np.random.default_rng(0); d = []
for _ in range(B):
    i = rng.integers(0, len(va), len(va)); d.append(macro_auc(Y[i], e1[i], W[i]) - macro_auc(Y[i], e0[i], W[i]))
lo, hi = np.percentile(d, [2.5, 97.5]); print(f"  bootstrap gain 95% CI [{lo:+.4f}, {hi:+.4f}]  P(gain>0) {np.mean(np.array(d) > 0):.3f}")
