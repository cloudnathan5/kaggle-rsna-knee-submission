"""Full-corpus hybrid label table (2026-10-06): weak_labels_hybrid.csv already holds the September Opus relabel for 1000 studies
(8 'win' labels, rank-preserving quantile map onto the weak table's marginal; the other 4 labels stay weak). This adds the remaining
3407 studies labelled by Opus 5.5 (.work/relabel/full/out_*.json, same CRITERIA.md prompt) with the SAME recipe: for each win label,
map the Opus probability's rank quantile (within the 3407) onto the weak table's empirical quantiles over those same 3407 studies.
The 1000 September rows are copied unchanged. Writes data/labels/weak_labels_hybrid_full.csv and prints sanity checks."""
import json, glob, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
L = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
     "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
WIN = ["ACL", "MCL", "Medial Meniscus", "Medial OA", "Lateral OA", "PF OA", "Contusion", "Fracture"]
R = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(R))
idx = json.load(open(os.path.join(R, "full", "index.json")))
rows = {}
for f in sorted(glob.glob(os.path.join(R, "full", "out_*.json"))):
    for x in json.load(open(f)): rows[idx[str(x["i"])]] = x["labels"]
O = pd.DataFrame(rows).T[L].astype(float); O.index.name = "StudyInstanceUID"
w = pd.read_csv(os.path.join(ROOT, "data/labels/weak_labels_avg.csv")).set_index("StudyInstanceUID")[L]
h = pd.read_csv(os.path.join(ROOT, "data/labels/weak_labels_hybrid.csv")).set_index("StudyInstanceUID")[L]
sept = pd.read_csv(os.path.join(R, "opus_1000_raw.csv")).set_index("StudyInstanceUID")[L]
new = [u for u in w.index if u not in set(sept.index)]
missing = [u for u in new if u not in O.index]
print(f"Opus 5.5 rows {len(O)}, new studies {len(new)}, missing {len(missing)}")
assert not missing, "some new studies have no Opus 5.5 labels"
O.to_csv(os.path.join(R, "opus55_3407_raw.csv"))

out = h.copy()
for c in WIN:
    q = (rankdata(O.loc[new, c], method="average") - 0.5) / len(new)          # rank quantile in (0, 1), ties averaged
    out.loc[new, c] = np.quantile(w.loc[new, c].values, q)
out.to_csv(os.path.join(ROOT, "data/labels/weak_labels_hybrid_full.csv"))
print("wrote data/labels/weak_labels_hybrid_full.csv", out.shape)

print(f"\n{'label':18s} {'prev>0.5 opus55':>15s} {'sept opus':>10s} {'weak(new)':>10s} | spearman vs weak: {'opus55/new':>10s} {'sept/1000':>10s}")
for c in L:
    print(f"{c:18s} {np.mean(O.loc[new, c] > .5):15.3f} {np.mean(sept[c] > .5):10.3f} {np.mean(w.loc[new, c] > .5):10.3f} | "
          f"{'':18s}{O.loc[new, c].corr(w.loc[new, c], method='spearman'):10.3f} {sept[c].corr(w.loc[sept.index, c], method='spearman'):10.3f}"
          + ("  *" if c in WIN else ""))
d = (out - w).abs()
print(f"\nmean |hybrid_full - weak| on win labels: new rows {d.loc[new, WIN].values.mean():.4f}, sept rows {d.loc[sept.index, WIN].values.mean():.4f}")
print(f"supervised cells (|p-0.5|>0.1, mask band): weak {np.mean(np.abs(w.values - .5) > .1):.3f}, hybrid {np.mean(np.abs(h.values - .5) > .1):.3f}, hybrid_full {np.mean(np.abs(out.values - .5) > .1):.3f}")
