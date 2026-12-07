"""Compare two teacher OOF npz files (scripts/assemble_oof.py output) on the yardsticks we have.
gold-58 is the clean one: no teacher of either round ever trained on gold, and the gold rows are fold-model means.
Pool OOF metrics are printed too, but a round-2 teacher's are leak-biased (its targets carried round-1 soft labels that were
fit on the held-out fold's labels), so only gold decides. Paired study-level bootstrap on the gold difference.
usage: python scripts/compare_teachers.py <old.npz> <new.npz> [--boot 2000]"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_local import LABELS, macro_auc

old, new = sys.argv[1], sys.argv[2]; B = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 2000
def load(p): z = np.load(p); return pd.DataFrame(z["P"], index=z["studies"], columns=LABELS)
A, N = load(old), load(new)
gold = pd.read_csv("data/labels/gold_58.csv").set_index("StudyInstanceUID")[LABELS]; gold = gold[gold.index.isin(A.index)]
Yg, Pa, Pn = gold.values, A.loc[gold.index].values, N.loc[gold.index].values
ga, gn = macro_auc(Yg, Pa), macro_auc(Yg, Pn)
print(f"gold-58 ({len(gold)} studies, leak-free): old {ga:.4f}  new {gn:.4f}  diff {gn - ga:+.4f}")
rng = np.random.default_rng(0); d = []
for _ in range(B):
    i = rng.integers(0, len(gold), len(gold)); d.append(macro_auc(Yg[i], Pn[i]) - macro_auc(Yg[i], Pa[i]))
d = np.array(d); print(f"  paired bootstrap 95% CI [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]  P(new > old) {np.mean(d > 0):.3f}")
print("  per label (old -> new):", ", ".join(f"{c} {macro_auc(Yg[:, [k]], Pa[:, [k]]):.3f}->{macro_auc(Yg[:, [k]], Pn[:, [k]]):.3f}" for k, c in enumerate(LABELS)))
for f in ("weak_labels_avg.csv", "weak_labels_hybrid.csv"):
    w = pd.read_csv(f"data/labels/{f}").set_index("StudyInstanceUID")[LABELS]; w = w[w.index.isin(A.index) & ~w.index.isin(gold.index)]
    Y = w.values; W = (np.abs(Y - 0.5) >= 0.1).astype(np.float32)
    print(f"pool OOF vs {f} ({len(w)}; round-2 leak-biased): old {macro_auc(Y, A.loc[w.index].values, W):.4f}  new {macro_auc(Y, N.loc[w.index].values, W):.4f}")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
print(f"agreement: corr of logits old vs new {np.corrcoef(lg(A.values).ravel(), lg(N.values).ravel())[0, 1]:.4f}")
