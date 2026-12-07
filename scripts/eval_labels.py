"""Score public report-derived label tables against the 58 gold-labelled studies and export a merged table."""
import sys, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
S = sys.argv[1]
L = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA","PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
tr = pd.read_csv(S+'/comp/train.csv'); gold = tr.dropna(subset=L).set_index('StudyInstanceUID')[L]
print('gold', gold.shape)
srcs = {
 'steven_v4': pd.read_csv(S+'/labels/rsna-knee-llm-report-labels/llm_labels_v4_blend.csv'),
 'steven_v2': pd.read_csv(S+'/labels/rsna-knee-llm-report-labels/llm_labels_v2.csv'),
 'pilkwang_v2': pd.read_csv(S+'/labels/rsna-knee-llm-labels/report_labels_v2.csv'),
 'lixin_gpt': pd.read_csv(S+'/labels/rsna-knee-llm-report-labels-sol56/report_labels_gpt56sol.csv'),
}
q = pd.read_csv(S+'/labels/rsna-knee-abnormality-qwen3-8b-weak-labels/weak_labels_v2_filled.csv')
qq = pd.DataFrame({'StudyInstanceUID': q.StudyInstanceUID})
for l in L: qq[l] = q[f'{l}__label'] if f'{l}__label' in q else np.nan
srcs['laymond_qwen'] = qq
tabs = {}
for k, df in srcs.items():
    df = df.set_index('StudyInstanceUID')[L].apply(pd.to_numeric, errors='coerce'); tabs[k] = df
    print(f"{k:14s} rows={len(df)} nan_frac={df.isna().mean().mean():.3f} mean={df.mean().mean():.3f}")
def macro(df):
    g = gold.join(df, rsuffix='_p', how='inner'); out = {}
    for l in L:
        y = g[l].values; p = g[l+'_p'].fillna(0.5).values
        out[l] = roc_auc_score(y, p) if len(set(y)) > 1 else np.nan
    return out, len(g)
rows = []
def add(name, df):
    a, n = macro(df); rows.append(dict(src=name, n=n, macro=np.nanmean(list(a.values())), **{l: round(v, 3) for l, v in a.items()}))
for k, df in tabs.items(): add(k, df)
avg = (tabs['steven_v4'] + tabs['pilkwang_v2']) / 2; add('avg(steven_v4,pilkwang_v2)', avg)
add('avg3(+lixin)', (tabs['steven_v4'] + tabs['pilkwang_v2'] + tabs['lixin_gpt']) / 3)
add('avg4(+qwen)', (tabs['steven_v4'] + tabs['pilkwang_v2'] + tabs['lixin_gpt'] + tabs['laymond_qwen'].reindex(tabs['steven_v4'].index)) / 4)
r = pd.DataFrame(rows).set_index('src'); pd.set_option('display.width', 250); print(r.round(3).to_string())
avg.fillna(0.5).reset_index().to_csv('data/labels/weak_labels_avg.csv', index=False)
gold.reset_index().to_csv('data/labels/gold_58.csv', index=False)
print('exported data/labels/weak_labels_avg.csv', avg.shape)
