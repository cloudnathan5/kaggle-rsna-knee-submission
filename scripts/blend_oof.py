"""Offline blend of feature-head OOF predictions (fold 0) with a small weight grid.
usage: uv run python scripts/blend_oof.py <oof_dir_a> <oof_dir_b> [...]   (each dir holds an oof.npz from a fhead kernel)"""
import sys, itertools, numpy as np
sys.path.insert(0, "kaggle/train"); from train_wnn import macro_auc
Z = [np.load(d + "/oof.npz", allow_pickle=True) for d in sys.argv[1:]]
for z in Z[1:]: assert (z["studies"] == Z[0]["studies"]).all() and (z["fold_of"] == Z[0]["fold_of"]).all()
m = Z[0]["fold_of"] == 0; Y, W, Yg = Z[0]["Y"][m], Z[0]["W"][m], Z[0]["Y_gold"]
zs = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
V = [zs(z["oof_sgd"][m]) for z in Z]; G = [zs(z["gold_sgd"]) for z in Z]
for i, d in enumerate(sys.argv[1:]): print(f"{d.split('/')[-1]:14s} val {macro_auc(Y, V[i], W):.4f}  gold {macro_auc(Yg, G[i]):.4f}")
best = None
for w in itertools.product(*[np.arange(0, 1.01, 0.1)] * len(Z)):
    if abs(sum(w) - 1) > 1e-6: continue
    v = macro_auc(Y, sum(a * b for a, b in zip(w, V)), W)
    if best is None or v > best[0]: best = (v, w)
w = best[1]; g = macro_auc(Yg, sum(a * b for a, b in zip(w, G)))
print("best val weights", [round(x, 1) for x in w], f"val {best[0]:.4f}  gold {g:.4f}")
eq = [1 / len(Z)] * len(Z)
print("equal weights", f"val {macro_auc(Y, sum(a * b for a, b in zip(eq, V)), W):.4f}  gold {macro_auc(Yg, sum(a * b for a, b in zip(eq, G))):.4f}")
