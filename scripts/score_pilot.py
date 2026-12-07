"""Score blind pilot labels against the 58 gold studies next to the current weak labels and their average."""
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
L = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA","PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
key = pd.read_csv(".work/relabel/pilot_key.csv")
import sys, os
files = sys.argv[1:] or [".work/relabel/pilot_labels.csv"]
def load(f): return pd.read_csv(f).merge(key, left_on="id", right_on="rid").set_index("StudyInstanceUID")[L]
gold = pd.read_csv("data/labels/gold_58.csv").set_index("StudyInstanceUID")[L]
weak = pd.read_csv("data/labels/weak_labels_avg.csv").set_index("StudyInstanceUID")[L].loc[gold.index]
tabs = [("current weak", weak)]
for f in files:
    p = load(f).loc[gold.index]; assert p.notna().all().all(), f"missing values in {f}"
    tabs += [(os.path.basename(f), p), ("avg(current, " + os.path.basename(f) + ")", (weak + p) / 2)]
rows = {}
for name, t in tabs:
    rows[name] = {l: roc_auc_score(gold[l], t[l]) for l in L}
df = pd.DataFrame(rows).T; df["macro"] = df.mean(axis=1)
pd.set_option("display.width", 250); print(df.round(3).to_string())
