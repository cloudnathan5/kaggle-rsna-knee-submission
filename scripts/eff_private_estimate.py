"""Estimate our PRIVATE efficiency rank from the last public efficiency-LB snapshot + the final public and private leaderboards.

The snapshot (ryanholbrook/rsna-knee-abnormalities-efficiency-lb -> full_leaderboard.csv) has EfficiencyRank, TeamName and the
PublicScore of each team's efficiency entry, but no runtimes. Efficiency = -AUC/(maxAUC - 0.5) + runtime_s/32400 (lower wins), so
the ranking only constrains runtimes:
  - E_i is non-decreasing in rank and E_i >= -k*p_i (runtime >= 0)  -> lower envelope E_low_i = running max of -k*p_i
  - our own E is known (public AUC + measured runtime), so teams above us have E_i <= E_ours and teams below have E_i >= E_ours.
Private: E'_i = E_i + k*p_i - k'*q_i, with q_i = p_i - drop_i, drop_i = (team's best public) - (team's best private) from the two
final leaderboards (assumes the efficiency entry drops like the team's best entry), k' = 1/(best private - 0.5).
Scenarios for the unknown E_i: "envelope" (each rival as fast as its rank allows, clipped to our anchor), "best" (gaps that favour
us), "worst" (gaps that hurt us).
usage: python scripts/eff_private_estimate.py <snapshot.csv> <public_lb.csv> <private_lb.csv> [our_runtime_min=7.8] [team=ohioboy]
       [our_eff_entry_private=0.922]   (rv2 57088329: public 0.940 / private 0.922)
"""
import sys
import numpy as np, pandas as pd

snap_f, pub_f, priv_f = sys.argv[1:4]
RT = float(sys.argv[4]) if len(sys.argv) > 4 else 7.8
TEAM = sys.argv[5] if len(sys.argv) > 5 else "ohioboy"
OUR_Q = float(sys.argv[6]) if len(sys.argv) > 6 else 0.922   # our efficiency entry (rv2), not the team-best private


def lb(path):
    d = pd.read_csv(path)
    d.columns = [c.strip().lstrip("﻿") for c in d.columns]
    return d.drop_duplicates("TeamName").set_index("TeamName")["Score"].astype(float)


s = pd.read_csv(snap_f).sort_values("EfficiencyRank").reset_index(drop=True)
pub, priv = lb(pub_f), lb(priv_f)
k = 1 / (s.PublicScore.max() - 0.5)                  # snapshot's scale (maxAUC = best public score at the time)
kp = 1 / (priv.max() - 0.5)                          # final scale (maxAUC = best private score)
p = s.PublicScore.values
me = int(np.flatnonzero(s.TeamName.values == TEAM)[0])
E_me = -k * p[me] + RT * 60 / 32400

drop = (pub - priv).reindex(s.TeamName).values
known = ~np.isnan(drop)
med = np.nanmedian(drop)
q = p - np.where(known, drop, med)                   # private AUC of each efficiency entry (teams missing from a LB get the median drop)
q[me] = OUR_Q

E_low = np.maximum.accumulate(-k * p)
idx = np.arange(len(s)); above = idx < me
slope = (E_me - E_low[0]) / me                       # E gained per rank between #1 (runtime ~0) and us


def linear(sl):
    """central case: E rises linearly with rank through our anchor, kept >= -k*p (runtime >= 0) and monotone."""
    E = np.maximum.accumulate(np.maximum(E_me + sl * (idx - me), -k * p))
    return np.where(above, np.minimum(E, E_me), np.maximum(E, E_me))


scen = {
    "linear": linear(slope),
    "linear/2": linear(slope / 2),                    # denser field around us -> more sensitive to drop differences
    "best": np.where(above, E_me, np.maximum(E_low, E_me) + 10),     # rivals above sit right on us; rivals below are far behind
    "worst": np.where(above, E_low, np.maximum(E_low, E_me)),        # rivals above are far ahead; rivals below sit right on us
}
print(f"snapshot: {len(s)} teams, us = rank {me + 1} (public {p[me]:.3f}, runtime {RT} min, E {E_me:.4f}); k {k:.4f} -> k' {kp:.4f}")
print(f"drops: median {med:.4f}, IQR {np.nanpercentile(drop, 25):.4f}..{np.nanpercentile(drop, 75):.4f}, matched {known.sum()}/{len(s)}; "
      f"ours {p[me] - q[me]:.4f} (private {q[me]:.3f})")
for name, E in scen.items():
    Ep = E + k * p - kp * q
    Ep[me] = -kp * q[me] + RT * 60 / 32400
    rank = int((Ep < Ep[me]).sum()) + 1
    print(f"{name:9s} private efficiency rank ~{rank}")
# who moves around us under the central (linear) scenario
E = scen["linear"]; Ep = E + k * p - kp * q; Ep[me] = -kp * q[me] + RT * 60 / 32400
s["E_priv"] = Ep; s["q"] = q; s["drop"] = p - q
print(s.assign(new_rank=s.E_priv.rank(method="min").astype(int)).iloc[max(0, me - 12):me + 13]
      [["EfficiencyRank", "new_rank", "TeamName", "PublicScore", "q", "drop"]].to_string(index=False))
