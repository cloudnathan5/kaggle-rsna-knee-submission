"""Score an LLM labeller's jsonl against gold-58, side by side with the weak table and Opus.
usage: python score_labeler.py <labeller.jsonl> [name]"""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

L = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
     "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
WIN = ["ACL", "MCL", "Medial Meniscus", "Medial OA", "Lateral OA", "PF OA", "Contusion", "Fracture"]
path = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "llm"
rows, errs, comp = {}, 0, []
for l in open(path):
    d = json.loads(l)
    if "error" in d: errs += 1; continue
    rows[d["uid"]] = d["labels"]; comp.append(d.get("usage", {}).get("completion_tokens", 0))
X = pd.DataFrame(rows).T[L]
g = pd.read_csv("data/labels/gold_58.csv").set_index("StudyInstanceUID")[L]
w = pd.read_csv("data/labels/weak_labels_avg.csv").set_index("StudyInstanceUID")[L]
o = pd.read_csv(".work/relabel/opus_1000_raw.csv").set_index("StudyInstanceUID")[L]
gi = [u for u in g.index if u in X.index]
print(f"{name}: {len(X)} labelled, {errs} errors, {len(gi)}/58 gold covered, "
      f"median completion tokens {int(np.median(comp)) if comp else 0}")

def auc(P, c, idx):
    y = (g.loc[idx, c] >= 0.5).astype(int)
    return roc_auc_score(y, P.loc[idx, c]) if y.nunique() > 1 else np.nan

print(f"\n{'label':18s} {'weak':>6s} {'opus':>6s} {name:>6s}")
tot = {"weak": [], "opus": [], name: []}
for c in L:
    a, b, x = auc(w, c, gi), auc(o, c, gi), auc(X, c, gi)
    if np.isnan(a): continue
    tot["weak"].append(a); tot["opus"].append(b); tot[name].append(x)
    mark = " *" if c in WIN else ""
    print(f"{c:18s} {a:6.3f} {b:6.3f} {x:6.3f}{mark}")
print(f"{'MACRO (12)':18s} " + " ".join(f"{np.mean(v):6.3f}" for v in tot.values()))
wi = [L.index(c) for c in WIN]
print(f"{'MACRO (8 used)*':18s} " + " ".join(f"{np.mean([v[i] for i in wi]):6.3f}" for v in tot.values()))

ng = [u for u in X.index if u in o.index and u not in set(g.index)]
if ng:
    print(f"\nagreement with Opus on {len(ng)} non-gold studies (spearman):")
    for c in WIN: print(f"  {c:18s} {X.loc[ng, c].astype(float).corr(o.loc[ng, c], method='spearman'):.3f}")
