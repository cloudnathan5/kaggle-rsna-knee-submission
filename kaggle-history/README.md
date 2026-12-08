# Kaggle history exports

Pulled with the Kaggle CLI on 2026-11-15, after the competition closed.

| file | contents |
|---|---|
| `submissions.csv` | All 51 submissions: id, timestamp, description, status, public and private AUC (`kaggle competitions submissions`) |
| `efficiency_leaderboard_top100.csv` | Top 100 of the final private efficiency leaderboard (6,213 teams), from ryanholbrook's public `rsna-knee-abnormalities-efficiency-lb` notebook output dated 2026-10-27. This entry is row 82 |

Final-board scoring: `EfficiencyScore = −2.1702 · PrivateScore + ScoringTime / 32400`. The AUC weight is
1 / (0.5 − 0.9608), where 0.9608 is the best private AUC.
