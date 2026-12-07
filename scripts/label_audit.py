"""Audit the weak label table: per-label training coverage (non-masked cells) and, on the 58 gold studies,
how the report-silent cells behave (positive rate) vs explicit cells."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
L = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA","PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
gold = pd.read_csv("data/labels/gold_58.csv").set_index("StudyInstanceUID")[L]
weak = pd.read_csv("data/labels/weak_labels_avg.csv").set_index("StudyInstanceUID")[L]
band = 0.1
pool = weak[~weak.index.isin(gold.index)]
rows = []
for l in L:
    y = pool[l]; expl = (y - 0.5).abs() >= band
    g = gold[l]; wg = weak.loc[gold.index, l]; eg = (wg - 0.5).abs() >= band
    auc_expl = roc_auc_score(g[eg], wg[eg]) if eg.sum() > 3 and g[eg].nunique() == 2 else np.nan
    rows.append(dict(label=l, train_coverage=round(expl.mean(), 3), train_pos_rate_expl=round((y[expl] >= 0.5).mean(), 3),
                     gold_prev=round(g.mean(), 3), gold_silent_n=int((~eg).sum()), gold_pos_rate_silent=round(g[~eg].mean(), 3) if (~eg).sum() else np.nan,
                     gold_pos_rate_expl=round(g[eg].mean(), 3), label_auc_on_expl=round(auc_expl, 3)))
print(pd.DataFrame(rows).set_index("label").to_string())
