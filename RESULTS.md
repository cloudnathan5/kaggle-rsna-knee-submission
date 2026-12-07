# Experiment log (fold 0 of 5 unless noted; val = weak labels on held-out fold, gold = 58 radiologist-labelled studies)

Input for all rows: cache slots (Sag FS, Cor FS, Ax FS, Sag nonFS, Cor nonFS), 16 slices, thermometer T=7 unless noted.

| run | data | model | input | config | val AUC | gold AUC | notes |
|---|---|---|---|---|---|---|---|
| base1 | shard 0 (1469) | NB tuples | pool3 64px | N=50k n=8 | 0.665 | 0.668 | 19 gold only |
| base1 | shard 0 (1469) | SGD tuples | pool3 64px | N=50k n=8, 6 ep | 0.660 | 0.653 | still rising |
| cnnref1 | shard 0 (1469) | 3D CNN w24 | pool3 64px | 15 ep, T4 | 0.707 | 0.679 | reference |
| base2 | full (4349) | NB tuples | pool3 64px | N=50k n=8 | 0.678 | 0.665 | fit 74 s |
| base2 | full (4349) | SGD tuples | pool3 64px | N=50k n=8, 12 ep | 0.694 | 0.669 | +0.002/epoch at end |
| cnnref2 | full (4349) | 3D CNN w32 | pool3 64px | 25 ep, T4 | 0.758 | 0.705 | reference ceiling at this input |
| n6w | full | NB tuples | pool3 64px | N=100k n=6 win 3x8x8 | 0.679 | 0.668 | same as N=50k n=8 |
| n6w | full | SGD tuples | pool3 64px | N=100k n=6, 12 ep | 0.691 | 0.667 | capacity not the limit |
| n12nb | full | NB tuples | pool3 64px | N=30k n=12 | 0.673 | 0.661 | larger tuples slightly worse |
| cnnref3 | full | 3D CNN w32 | pool2 crop64 | 25 ep, T4 | 0.765 | 0.730 | crop helps gold most |
| dwn1 | full | 2-layer DWN (EFD) | pool3 64px | N1=50k n=8, N2=8k n2=6, 15 ep | 0.683 | 0.662 | ~45 s/epoch; not better than 1 layer |
| crop2 | full | SGD tuples | pool2 crop64 | N=50k n=8, 20 ep | 0.708 | 0.683 | +1.4 over pool3; still rising |
| crop1 | full | SGD tuples | pool1 crop96 | N=50k n=8, 20 ep | 0.702 | 0.681 | full-res not better than pool2 |
| shift5 | full | SGD tuples | pool2 crop64 | + 5 shifts aug/TTA, 20 ep | 0.704 | 0.679 | shift aug did not help |
| cnnref4 | full | 3D CNN w32 | pool1 crop96 | 25 ep, T4 | 0.760 | 0.725 | same plateau as pool2 crop64 |
| diff6 | full | NB / SGD tuples | pool2 crop64 + 6 diff bits | N=50k n=8, 20 ep | 0.671 / 0.689 | 0.647 / 0.655 | edge bits hurt |
| sgdbig | full | SGD tuples | pool3 64px | N=100k n=8, 25 ep | 0.704 | 0.675 | gain is from epochs, not neurons |
| combo1 | full | SGD tuples | pool2 crop64 + diff6 + 5 shifts | N=50k n=8, 30 ep | 0.697 | 0.661 | worse than plain crop2 |

## Hybrid: frozen backbone features -> heads (features: 5 slots x 16 slices, mean+max pooled per slot)
| run | features | head | config | val AUC | gold AUC | notes |
|---|---|---|---|---|---|---|
| fhead-r18a | ImageNet ResNet18 (5120-d) | logistic regression | C=0.05 | 0.783 | 0.781 | 43 s fit |
| fhead-r18a | ImageNet ResNet18 | NB tuples | T=8, N=20k n=8 | 0.722 | 0.697 | |
| fhead-r18a | ImageNet ResNet18 | SGD tuples (WNN) | T=8, N=20k n=8, 20 ep | 0.766 | 0.733 | still rising; loss 0.47 (overfit risk) |
| t15 | full | SGD tuples | pool2 crop64, T=15 | N=50k n=8, 25 ep | 0.714 | 0.686 | best pixel-only WNN |

## Submissions
| id | time (UTC) | notebook | model | public LB | notes |
|---|---|---|---|---|---|
| 56137695 | 2026-09-10 05:10 | rsna-knee-wnn-submit-final1 v2 | pixel WNN (final1: pool2 crop64 T7 N=50k n=8, 25 ep, all 4407 studies) | **0.698** | dry run 17 s for 3 studies after bounded globs (was 515 s) |
| ms1 | full | SGD tuples | scales 3+2, crop56, diff6, 5 shifts | N=60k n=8, 30 ep | 0.687 | 0.659 | multi-scale + extras worse |
| 56137840 | 2026-09-10 05:25 | rsna-knee-hyb-submit-r18a v1 | hybrid: frozen ImageNet ResNet18 features -> WNN tuple head (r18final: T8 N=20k n=8, 30 ep) | **0.756** | dry run 22 s for 3 studies on T4 |
| fhead-r50a | ImageNet ResNet50 (20480-d) | logistic regression | C=0.05 | 0.776 | 0.729 | worse than ResNet18 |
| fhead-r50a | ImageNet ResNet50 | SGD tuples (WNN) | T=8, N=20k n=8, 20 ep | 0.751 | 0.708 | worse than ResNet18 |
| crop2long | full | SGD tuples | pool2 crop64 | N=50k n=8, 50 ep | 0.729 | 0.705 | still rising ~+0.005/10 ep |
| fhead-r18b | ImageNet ResNet18 | SGD tuples (WNN) | T=16, N=40k n=8, 40 ep, lr 0.02 | 0.761 | 0.728 | no gain over r18a; overfits |
| fhead-r18c | ImageNet ResNet18 | SGD tuples (WNN) | T=8, N=20k **n=4**, 30 ep | 0.782 | 0.755 | best WNN head; still rising |
| fhead-r18d | ImageNet ResNet18 | SGD tuples (WNN) | T=8, N=40k n=2, 30 ep | 0.775 | 0.751 | n=4 is the sweet spot |
| fhead-rad50a | RadImageNet ResNet50 (20480-d) | LR / NB / SGD n=8 | T=8 | 0.719 / 0.645 / 0.692 | 0.679 / 0.601 / 0.664 | worse than ImageNet ResNet18 (possible preprocessing mismatch) |
| 56138420 | 2026-09-10 06:02 | rsna-knee-hyb-submit-r18c v1 | hybrid v2: ResNet18 features -> WNN head n=4 (r18cfinal, 50 ep) | **0.778** | dry run 26 s |
| fhead-r18d32 | ImageNet ResNet18, 32 slices, mean+max+std (7680-d) | LR / SGD n=4 | T=8, N=20k, 30 ep | 0.785 / 0.783 | 0.780 / 0.751 | no gain over 16 slices; head plateau ~0.78 |
| fhead-r18c5f | ImageNet ResNet18 | SGD tuples n=4, **5-fold** | T=8, N=20k, 30 ep | 0.789 ± 0.005 | 0.759 | folds 0.782/0.797/0.786/0.787/0.792; LB 0.778 consistent |
| t15long | full | SGD tuples | pool2 crop64, T=15 | N=50k n=8, **100 ep** | 0.739 | 0.721 | best pixel-only WNN; +0.003 over last 25 ep |
| 56139908 | 2026-09-10 07:35 | rsna-knee-wnn-submit-final2 v1 | pixel WNN v2 (final2: T15, 100 ep) | **0.732** | CPU notebook |
| 56140218 | 2026-09-10 08:05 | rsna-knee-ens-submit-r18c-f2 v1 | ensemble 0.7*z(hybrid n=4) + 0.3*z(pixel T15 100ep) | 0.778 | dry run 23 s on T4 |

## Fine-tuned backbone (2.5D ResNet18, ImageNet init, 5 slots x 16 slices, mean+max per slot, masked BCE on weak labels)
| run | config | val AUC (fold 0) | gold AUC | notes |
|---|---|---|---|---|
| ft-r18a | 8 ep OneCycle, lr 3e-4/1e-3, batch 4x2, flip+shift+slice jitter, T4 | 0.822 | 0.821 | CNN's own head; 6 min/epoch; still rising at end |
| fhead-ft18a | features from ft-r18a backbone | LR / NB / **WNN n=4** (T=8, N=20k, 30 ep) | 0.817 / 0.804 / **0.831** | 0.803 / 0.778 / **0.823** | WNN head beats the CNN's own head (0.822) and LR; not submitted (holding submissions) |
| fhead-ft18b | features from ft-r18a backbone | WNN n=4, T=16, N=40k, 40 ep | 0.831 | 0.828 | same as ft18a: head saturated; gains must come from the backbone |
| ft-r18b | 16 ep OneCycle, same setup | 0.854 | 0.857 | CNN head; flat over last 2 epochs |
| fhead-ft18c | features from ft-r18b backbone (16 ep) | LR / NB / **WNN n=4** (T=8, N=20k, 30 ep) | 0.839 / 0.815 / **0.858** | 0.832 / 0.784 / **0.847** | WNN head +0.4 over CNN head on val; best so far; not submitted |
| ft18c blend (offline, OOF) | same | 0.7·z(WNN) + 0.3·z(LR) | 0.861 | 0.853 | from oof.npz, no submission used |
| ft-r34a | ResNet34, 16 ep, same setup | 0.850 | 0.843 | no gain over ResNet18, 9.7 min/epoch; capacity is not the limit |
| ft-r18c2 | ResNet18 on cache v2 (256 px crop, 24 of 40 slices), 16 ep, batch 2x4 | 0.858 | 0.836 | 12.8 min/epoch; no gain over 192 px cache |
| fhead-ft18c2 | features from ft-r18c2 (256 px) | LR / NB / **WNN n=4** | 0.848 / 0.827 / **0.861** | 0.819 / 0.790 / 0.844 | best single head |
| OOF blend | 192 + 256 WNN heads, 50/50 z-scored | | **0.869** | **0.856** | offline; + both LR heads → 0.874 / 0.858 |
| ft-eb0a | EfficientNet-B0, 192 px cache, 16 ep, batch 4x2 | **0.864** (best epoch ~9) | ~0.866 | best single backbone; overfits after epoch 9 (loss 0.42), 12.5 min/epoch |
| verify-multi | infer_multi.py decoder vs both training caches, 12 studies | — | — | byte-identical (max diff 0) for v1 and v2 geometries |
| fhead-eb0a | features from ft-eb0a (EffB0) | LR / NB / **WNN n=4** | 0.858 / 0.818 / **0.861** | 0.860 / 0.791 / 0.852 | WNN head slightly below EffB0's own head (0.864) |
| OOF blend 3-way | ft18c + ft18c2 + eb0a WNN heads, equal z-scored weights | | **0.873** | **0.861** | searched weights 0.2/0.4/0.4 give the same; use equal |
| blend3 dry run | rsna-knee-multi-submit-blend3 v1 (T4): r18bf + r18c2f + eb0final, equal weights | — | — | 3 test studies in 25 s incl. model load; valid submission.csv; staged, NOT submitted |

## Label quality (report → label), scored on the 58 gold studies
| label source | macro AUC vs gold | notes |
|---|---|---|
| current weak table (avg stevenleehans v4 + pilkwang v2) | 0.889 | weak: Lat OA 0.808, Synovitis 0.803, Fracture 0.815, Contusion 0.830, Effusion 0.843 |
| blind LLM relabel pilot (Opus-class subagent, host criteria, anonymized shuffled reports) | **0.916** | Fracture 0.918, PF OA 0.961, Lat OA 0.878, Contusion 0.888; Baker's worse 0.903; Synovitis ~same 0.812; cost ~90k tokens / 58 reports |
| avg(current, pilot) | 0.907 | |
| Sonnet subagent, same blind protocol | 0.903 | ~112k tokens / 58 reports |
| Haiku subagent, same blind protocol | 0.589 | skimmed: most rows defaulted to 0.05 — unusable |
| Qwen3.8-27B local (vLLM BF16), fast JSON mode | 0.870 | 33 s for 58 reports |
| Qwen3.8-27B local, thinking mode | 0.890 | = current labels; 12.5 min / 58 reports (~16 h for all 4407); avg with current 0.894 |
| ft-eb0c2 | EfficientNet-B0 on cache v2 (256 px, 24 of 40 slices), 10 ep, batch 2x4 | **0.871** (ep 8) | 0.865 | best single backbone; 24.6 min/epoch |
| fhead-eb0c2h | features from ft-eb0c2 (EffB0 @256) | LR / NB / **WNN n=4** | 0.870 / 0.821 / **0.870** | 0.854 / 0.782 / 0.858 | best single WNN head |
| OOF blend 4-way | ft18c + ft18c2 + eb0a + eb0c2h WNN heads, equal weights | | **0.876** | **0.865** | searched 0.2/0.2/0.1/0.5 → 0.876 / 0.864 |
| cache3 probe | 150 mm physical crop, 256 px, 48 slices, 5 slots | — | — | native FOV 140–190 mm (median 161); crops centred and scale-consistent; full build = rsna-knee-cache3-shard-{0..4} |
| ft-eb0t2 | EffB0, cache v2, **adjacent-slice triplets**, 16 windows in span 0.06–0.94, 9 ep | **0.875** (ep 8) | **0.878–0.881** | vs 0.871 / 0.865 without triplets; 16.6 vs 24.6 min/epoch |
| fhead-eb0t2h | features from ft-eb0t2 (triplets) | LR / NB / **WNN n=4** | 0.873 / 0.827 / **0.873** | 0.874 / 0.810 / **0.874** | best single head; triplets help the head too |
| OOF blend 5-way | + eb0t2h, equal weights | | **0.877** | **0.869** | searched 0.1/0.2/0/0.3/0.4 → 0.878 / 0.871 |
| 56173551 | 2026-09-11 22:46 UTC | rsna-knee-multi-submit-blend4 v1 | blend4 equal weights: WNN heads on ft ResNet18@192 + ResNet18@256 + EffB0@256 + EffB0@256-triplets | **0.905** | CV 0.878 val / 0.869 gold; dry run 31 s; LB runs ~0.03 above gold |
| ft-eb0t3 | EffB0, **cache v3 (150 mm crop, 48 slices)**, triplets, 16 windows, 10 ep | 0.872 (ep 9) | 0.883–0.888 (best ep 7) | vs cache v2 triplets 0.875 / 0.878–0.881: val -0.003, gold +0.005; 15.3 min/epoch |
| fhead-eb0t3h | features from ft-eb0t3 (150 mm crop + triplets) | LR / WNN n=4 | 0.870 / 0.868 | 0.862 / **0.874** | |
| OOF blend 5-way | + eb0t3h, equal weights | | 0.878 | 0.870 | vs 4-way 0.878 / 0.869 — blending has plateaued |
| OOF blend 3-way (EffB0s only) | eb0c2h + eb0t2h + eb0t3h, equal | | 0.876 | **0.874** | best gold, one fewer backbone to run |
| ft-eb0L2 | EffB0, cache v2, triplets, **25 ep** | 0.873 (best val, early epoch) | **0.896 at ep 10**, 0.884–0.889 after | val peaks ~ep 8 then falls while gold stays high → val (weak labels) disagrees with truth for longer-trained models; checkpoint is saved on best val |
| ft-eb0L3 | EffB0, cache v3, triplets, **25 ep** | 0.869 (best val, ep 11) | **0.898 at ep 10**, 0.873–0.884 after | same val/gold divergence as eb0L2; checkpoint = ep 11 |
| fhead-eb0L2h | features from ft-eb0L2 (25 ep) | LR / WNN n=4 | 0.868 / **0.871** | 0.871 / **0.876** | backbone's own CNN head was ~0.89 gold → WNN head now costs ~0.015 gold |
| OOF blend 3-way | eb0L2h + eb0t2h + eb0t3h, equal | | 0.876 | **0.878** | best blend so far (searched 0.4/0.4/0.2 → 0.876 / 0.880) |
| fhead-eb0L3h | features from ft-eb0L3 (25 ep, v3) | WNN n=4 | 0.867 | 0.878 | |
| OOF blend 4 EffB0 heads | L2 + L3 + t2 + t3, equal | | 0.876 | **0.881** | |
| OOF blend 2 long heads | L2 + L3, equal | | 0.874 | **0.882** | best gold, fewest members |
| OOF blend all 6 heads | + r18 members, equal | | **0.879** | 0.878 | best val |
| 56185901 | 2026-09-12 ~13:0x UTC | rsna-knee-multi-submit-eff4 v1 | 4 EffB0 WNN heads, equal | **0.906** | CV 0.876 val / 0.881 gold; dry run 24 s |
| 56185909 | 2026-09-12 ~13:0x UTC | rsna-knee-multi-submit-all6 v1 | 6 WNN heads (4 EffB0 + 2 ResNet18), equal | **0.907** | CV 0.879 val / 0.878 gold; dry run 31 s — tests whether LB tracks gold or val |
| 56186961 | 2026-09-12 | rsna-knee-multi-submit-cnn2 v1 | REFERENCE: 2 long EffB0 with their own CNN heads (no WNN), equal | **0.916** | gold ~0.89 each; measures the weightless-head cost |

## Jointly trained weightless head (LUT classifier trained with the backbone)
- Design: pooled features → BatchNorm → fixed thermometer thresholds with straight-through bits → LUT layer (20k neurons × 4 bits, EFD gradients) → mean over neurons. An auxiliary linear head (weight 0.5) is used ONLY in training, because the gradient reaching the features through 20k averaged neurons is ~1e-4 on its own; inference uses the LUT head alone.
- Control = ft-eb0L3 (same backbone/cache/triplets, linear head): 0.869 val / 0.883–0.898 gold; its CNN-head submission scored 0.916 LB, vs 0.907 for WNN heads on frozen features.
| run | config | val AUC | gold AUC | notes |
|---|---|---|---|---|
| ft-lut3 | EffB0, cache v3, triplets, 14 ep, LUT head + aux linear | **0.763** | **0.714** | FAILED — plateaus at epoch 3, far below the linear head (0.869/0.883) and the frozen-feature WNN head (0.867/0.878). Likely too few updates per table entry (each study touches 20k of 320k entries, effective batch 8) plus bits shifting under BatchNorm. Joint training of the LUT classifier is a dead end at this scale. |
| 56192105 | 2026-09-12 | rsna-knee-multi-submit-cnn4 v1 | 4 fine-tuned EffB0, CNN heads, equal weights | **0.917** | vs 0.916 for the 2-model version; est. runtime ~19 min |

## Efficiency leaderboard economics (2026-09-12, from the public efficiency LB dump)
Source: `ryanholbrook/rsna-knee-abnormalities-efficiency-lb` → `full_leaderboard.csv` (3448 teams: EfficiencyRank, TeamName, PublicScore, DateSubmitted; runtimes are **not** published — the upstream data kernel is private).

Metric (from the Efficiency Prize Evaluation page, verbatim): `Efficiency = AUC/(Benchmark − maxAUC) + RuntimeSeconds/32400`, minimised. Benchmark = sample_submission = 0.5; maxAUC = 0.954 (public) ⇒ **E = −2.2026·AUC + t/32400**.
- Exchange rate: **0.01 AUC = 11.9 min of runtime**. +10 min needs +0.0084 AUC to break even, +20 min needs +0.0168.
- Our 4-member run is ~19.4 min ≈ 3.6 % of the 9 h budget. Driving runtime to *zero* would gain only 0.0074 AUC-equivalent, so **runtime optimisation is exhausted; all remaining headroom is accuracy.**
- Runtime dominates everyone else's placement: score alone explains almost nothing (0.954 appears at ranks 1 *and* 1785; 0.936 spans ranks 5–3082; 0.940 has median rank 2646). A 0.936 at 2 h scores E = −1.84, worse than our 0.917 at 19 min (E = −1.984).
- Rank lower bounds (rigorous, from the score-vs-rank chain assuming rivals had 0 runtime — so conservative): 0.917 @ 19.4 min **beats rank 132**. Calibration: our 0.778 entry is rank **1399** (team `ohioboy`, submission 56140218) where the same bound said 1505 (7 % loose), so the true placement of 0.917 is likely ~**120**.
- Guaranteed thresholds at 25 min runtime: 0.935 → top 93, 0.940 → top 59, 0.945 → top 29. Realistically rivals in the top 25 do spend 20–60 min, so the practical bar for a top-3 efficiency prize is ≈0.93–0.94 AUC at our speed.
- Affordable inference budgets at N≈1532 test studies (decode 0.464 s/study is 61 % of current cost and is shared): 4 members × 32 windows ≈ 27 min, × 48 windows ≈ 34 min, 4 members at 2× backbone cost ≈ 42 min. All are cheap relative to the AUC they would need to justify.
- Note for final scoring: only the (up to 2) submissions selected for the Leaderboard Prize are eligible, so one of the two final picks should be the efficiency-optimal one.

### Efficiency LB refresh 2026-09-13 22:28 UTC — rank 95 / 3593
- Our row: `95,ohioboy,0.917,Sat Sep 12 19:53:43 2026` → the **cnn4** submission (56192105), i.e. **auto-selection is by best PUBLIC SCORE, not best efficiency**. cnn2 (0.916 @ ~14.7 min) had the better efficiency score (−1.9860 vs −1.9795) and was passed over. Confirmed: the two final submissions must be picked **manually** at the deadline, one for accuracy and one for efficiency.
- Rank 95 vs my rigorous bound of "better than 134" → the score-chain bound is conservative by ~30 % in rank terms; trust it as a floor, not an estimate.
- We beat **1,414 teams that score higher than 0.917**, and only 2 of the 94 teams above us score lower — so we sit exactly at the accuracy frontier for our speed. Neighbours: #93 = 0.913 (faster than us), #96 = 0.940, #99 = 0.948 (both slower).
- New hard lower bound on our own scored runtime, from the lowest score above us (0.913): **≥ 4.7 min**. Consistent with the 19.4 min projection but does not pin it; Kaggle still exposes no runtime via the API.
- Rigorous score thresholds at 19.4 min runtime (conservative, real requirement is easier by roughly the same ~30 %): rank 75 → 0.9323, rank 50 → 0.9363, rank 25 → 0.9433, rank 10 → 0.9503, **rank 3 → 0.9613**. A top-3 efficiency prize therefore needs main-leaderboard-winning accuracy *at our speed*; top 25–50 is the realistic target from +0.015 AUC.
- LB notebook re-runs daily at ~22:28 UTC; its upstream data snapshot lags ~25 h.

## Geometry is saturated — coverage is NOT the lever (2026-09-17)
From `train_series.csv` (downloaded, 24371 series / 4407 studies):
- **~33.6 slices per native series** (819k slices / 24371 series). Cache v3 stores **48** slices per slot, i.e. it already *upsamples* past the native data.
- Our 16 sampled windows use adjacent-slice triplets at spacing 2.76 in a 48-slice volume, so consecutive windows cover 3 slices each and **tile the volume contiguously**. We already see essentially every native slice. **Going 16 → 32 windows would add pure redundancy, not information** — the planned coverage experiment is dead, and it would have cost ~5 GPU hours.
- `Fat_Suppression` is perfectly collinear with `Fluid_Sensitive` (fluid=1 ⟺ fat=1 in all 24371 rows), so the 5 slot keys already exhaust the sequence metadata; there is no extra slot to add.
- We do discard 3037 series (12.5%) where a study has 2+ series with the same (plane, fluid) key — worth ~12–20% of studies, a minor lever at best.
- Slot availability: Sagittal fluid=1 in 4150/4407 studies, Coronal fluid=0 in 3406 (77%), Axial fluid=0 in only 857 (19%) — dropping (Axial,0) for v2/v3 was correct.

**Implication:** with coverage saturated and EffB0 already overfitting after ~epoch 9, the remaining levers are (a) **resolution**, (b) label quality, (c) folds/data. Resolution has direct evidence: 192 px → 256 px cache gained ~0.007–0.011 val (eb0a 0.864 → eb0t2 0.875).

### cache4 build launched 2026-09-17
`--v4` geometry: 150 mm physical crop, **384 px** (0.39 mm/px vs v3's 0.586), **32 slices** (≈ native 33.6, so no loss), 5 slots. 8 shards × ~13 GB = ~104 GB, under the 20 GB/kernel output cap. Shards 0–4 pushed (CPU kernels have **no weekly quota**); 5–7 to follow as sessions free up. Target: train at res 384 when the GPU quota resets Sat 2026-09-19 00:00 UTC.

## WNN head + CNN head blended on the SAME backbone (2026-09-17)
`train_feat.py` now also scores the fine-tuned backbone's own classifier on the same folds (head = Sequential(Dropout, Linear), so at eval it is `X @ W.T + b` on the identical pooled vector — no forward pass). Kernels `rsna-knee-fhead-blend{l2,l3,t2,t3}` (CPU, free). Fold-0 val = 890 studies, gold = 58.

| backbone | CNN head val | WNN head val | best mix val | w*(CNN) | gold cnn → mix |
|---|---|---|---|---|---|
| eb0L2 | 0.8734 | 0.8713 | **0.8775** | 0.55 | 0.8940 → 0.8943 |
| eb0L3 | 0.8689 | 0.8671 | **0.8731** | 0.55 | 0.8972 → 0.8968 |
| eb0t2 | 0.8754 | 0.8725 | **0.8780** | 0.65 | 0.8782 → 0.8812 |
| eb0t3 | 0.8717 | 0.8675 | **0.8749** | 0.55 | 0.8821 → 0.8831 |

**The two heads DO decorrelate:** per backbone, mixing its own two heads beats its CNN head by a consistent **+0.003 to +0.004 val**, at a near-even optimal weight (0.55–0.65). This is the first evidence that the weightless head contributes something the linear head does not.

**But 4-model ensembling already captures most of it.** Pooling all 4 backbones per head type and then mixing the pools:

| w(CNN) | 0.00 | 0.50 | 0.70 | **0.75** | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| val | 0.8762 | 0.8834 | 0.8843 | **0.8844** | 0.8842 | 0.8836 |
| gold | 0.8813 | 0.8958 | 0.8981 | 0.8990 | **0.9003** | 0.8987 |

Net gain of adding the weightless heads to the 4-CNN ensemble is only **+0.0008 val / +0.0003 gold** (val optimum w=0.75; gold prefers w=0.90 but is 58 noisy, contaminated studies). Expected LB ≈ 0.917–0.918 — a hybrid that *matches* cnn4 rather than clearly beating it, which is still what we want since it makes the selected entry genuinely weightless-containing at ~zero runtime cost.

**Runtime caveat:** naively listing 8 members (4 CNN + 4 WNN) reruns each backbone twice → ~28.6 min, E = −1.9646, *worse* than cnn4's −1.9795 despite the higher score. The submission must apply both heads to **one** forward pass to stay at ~19.4 min.

### Dual-head inference (2026-09-18)
`infer_multi.py` members can now carry **both** heads and emit two weighted logit streams from **one** backbone pass (`both:<ft>:<head>:<w_cnn>:<w_wnn>` in `build_and_push_multi.py`). This keeps the hybrid at cnn4's ~19.4 min instead of the ~28.6 min that listing 8 separate members would have cost. Also fixed `find()` to try the lowercase slug — Kaggle lowercases kernel slugs when mounting, which broke `head.npz` lookup for `rsna-knee-fhead-eb0L2fin` (v1 ERROR).

| id | notebook | model | public LB |
|---|---|---|---|
| (pending) | rsna-knee-multi-submit-hyb4 v2 | **HYBRID**: 4 EffB0, each emitting its CNN head (w 0.75) + weightless tuple head (w 0.25) from one pass | submitted 2026-09-18 12:57 UTC |

Dry run: 3 studies, 4 members, 8 streams, 25.5 s incl. 17 s setup. Expected ≈ 0.917–0.918 from OOF (val 0.8844 vs 0.8836 CNN-only; gold 0.8990 vs 0.8987).

| 2026-09-18 12:54 | rsna-knee-multi-submit-hyb4 v2 | HYBRID: 4 EffB0, CNN head w0.75 + weightless head w0.25, one pass | **0.916** | vs cnn4 0.917 — the weightless head is a ~0.001 TAX, not a gain. OOF predicted +0.0008 val; LB gave −0.001, i.e. the offline yardstick cannot resolve differences this small (noise band ≈ ±0.002). |

### 384 px training (eb0r384a) — resolution is NOT the lever either (2026-09-18/19)
`rsna-knee-ft-eb0r384a`: EffB0 on cache4 (150 mm crop, 32 slices, **384 px**), triplets, 16 windows, 10 ep, batch 1 x accum 8 (effective study batch 8, same as prior runs). Ran 20:25 → 02:37 UTC, **34.5 min/epoch**, COMPLETE, best val 0.8547 (ep 7).

| epoch | 1 | 3 | 5 | **7** | 9 | 10 |
|---|---|---|---|---|---|---|
| val | 0.7184 | 0.8305 | 0.8526 | **0.8547** | 0.8490 | 0.8506 |
| gold | 0.7171 | 0.8504 | 0.8727 | **0.8880** | 0.8677 | 0.8781 |

Apples-to-apples comparator is **ft-eb0t3** (same 150 mm crop, same triplets, same 16 windows, same 10 epochs, 256 px, 48-slice cache):

| run | res | val | gold | min/epoch |
|---|---|---|---|---|
| ft-eb0t3 | 256 | **0.872** | 0.883–0.888 | 15.3 |
| ft-eb0r384a | 384 | 0.8547 | 0.888 | **34.5** |

**Verdict: 384 px costs 2.25x the GPU time per epoch and buys nothing** — val −0.017, gold flat (and gold is 58 noisy studies, so "flat" is the generous reading). The 192→256 gain (0.864 → 0.875) did not extrapolate. Ruled out as confounds: BN batch (the forward reshapes to 5 slots x 16 slices = 80 images per study, so BN sees 80 samples even at `--batch 1`), effective batch (8 in both), physical FOV (150 mm in both: 256 x 0.586 = 384 x 0.39 = 150 mm), and undertraining (val peaked at ep 7 and declined).

**Implication:** of the three levers named on 2026-09-17 — resolution, label quality, folds/data — **resolution is now dead alongside coverage/geometry**. Remaining: label quality and folds/data. Cache4 (104 GB, 8 shards, all built) has no demonstrated use; do not spend further GPU on 384 px.

## Full-data backbones: the +27% data lever works (2026-09-19)
All four earlier backbones trained on fold 0 only (3459 of 4407 studies). `--final` trains on all 4407 — **+27.4% data**, and folds in the 58 gold studies at full weight (the only real radiologist labels). Two new backbones, args byte-identical to `eb0t2`/`eb0t3` except `--final`:

| kernel | cache | train | min/epoch | epochs |
|---|---|---|---|---|
| `rsna-knee-ft-eb0f2` | v2 (256 px) | 4407 | 20.4 | 10 |
| `rsna-knee-ft-eb0f3` | v3 (256 px, 150 mm) | 4407 | 19.8 | 10 |

The `gold_auc` these runs print (rising 0.78 → 0.98) is **contaminated and meaningless** — gold studies are in the training set under `--final`. Epoch count was fixed a priori at 10 from the fold-0 gold peak (eb0L2/eb0L3 both peaked at ep 10). No held-out signal exists for these models; the LB was the only clean read.

Chain: `feats-effb0ft-eb0f{2,3}-r256` (21 min each) -> `fhead-eb0f{2,3}fin` (sgd, T8, 20k x 4-bit, 30 ep, `--final`) -> `multi-submit-hyb2f`, members `both:<ft>:<head>:0.75:0.25` (one backbone pass, two heads).

| id | notebook | model | public LB |
|---|---|---|---|
| 56370776 | rsna-knee-multi-submit-hyb2f v1 | **HYBRID**: 2 EffB0 trained on all 4407, CNN head w0.75 + weightless head w0.25, one pass | **0.920** |

**New best, and the first hybrid to beat the CNN-only baseline.** vs cnn4 0.917 (4 members, ~19.4 min) and hyb4 0.916 (4 members). It beats cnn4 **with half the members**, so the data gain is large enough to outweigh losing two ensemble members — strong evidence `--final` is worth ~+0.005 or more per backbone.

Three things this settles:
- **Data, not architecture, was the lever.** After coverage (2026-09-17) and resolution (2026-09-18) both came back dead, the untried 27% of the training set was the cheapest remaining gain — ~6.8 GPU h total.
- **The weightless head is no longer a tax.** On the 4-member config it cost 0.001 (0.917 -> 0.916). Here the hybrid *is* the best entry we have, so the efficiency-track requirement (a WNN-containing submission on the board) is met without sacrificing score.
- **Auto-selection now works for us.** Kaggle picks the best *public score*; hyb2f is simultaneously our best score and our best efficiency config, so the selection rule that passed over cnn2 on 2026-09-13 now lands on the right entry by itself.

Efficiency: same ~14.7 min class as cnn2, +0.004 AUC over it -> E improves by 2.203 x 0.004 = 0.0088 vs cnn2, and by a wider margin vs cnn4 which paid 4.6 extra minutes for less score. Exact rank pending the next LB refresh (~22:28 UTC daily, ~25 h data lag).

## Runtime-neutral development (2026-09-20)
Constraint: inference stays in the 2-member ~15 min class. No extra members, resolution, windows or slots.

**Dual-head mix weight is already optimal — lever closed.** Shipped `w_cnn=0.75` was inherited from the 4-model pool and never tuned for 2 members. Tuned it on fold-0 OOF (`fhead-blendt2` + `blendt3`, which carry `oof_cnn` alongside `oof_sgd`):

| w(CNN) | 0.00 | 0.30 | 0.50 | 0.70 | **0.75** | 0.90 | 1.00 |
|---|---|---|---|---|---|---|---|
| val | 0.8741 | 0.8790 | 0.8808 | 0.8813 | **0.8813** | 0.8807 | 0.8800 |
| gold | 0.8781 | 0.8856 | 0.8854 | 0.8879 | **0.8884** | 0.8886 | 0.8875 |

Grid optimum is w=0.70 (val 0.8813), identical to the shipped 0.75 — no gain available. Confirms the weightless head is worth +0.0013 val / +0.0009 gold over CNN-only at 2 members, consistent with hyb2f (0.920) beating cnn2 (0.916).

**Flip TTA rejected on cost, not merit.** Neither `extract_feats.py` nor `infer_multi.py` supports flips. Doubling the backbone pass costs +0.148 s/study = **+3.8 min** (15.6 -> 19.4 min), so it needs +0.0032 AUC just to break even on efficiency — more than flip TTA typically returns. Out of scope while the runtime constraint holds.

**Restored measurability: new `--holdgold` mode.** `--final` trains on the 58 gold studies, which is why hyb2f's `gold_auc` was meaningless and every `--final` choice (epoch count especially) was blind. `--holdgold` trains on all 4349 non-gold studies and keeps gold-58 clean:

| mode | train | val | gold |
|---|---|---|---|
| fold 0 | 3459 | 890 | held out (clean) |
| **`--holdgold`** | **4349 (+25.7%)** | 0 | **held out (clean)** |
| `--final` | 4407 | 0 | in train (contaminated) |

`rsna-knee-ft-eb0h3` (cache v3, 16 ep, `--holdgold`) launched as the control: validates the harness, locates the true epoch optimum at full data scale (the `--final` runs used 10 epochs picked blind from fold-0 evidence, which by step count is ~27% past the fold-0 peak), and becomes the baseline against which any label-table change is measured.

## 1000-report relabel subset check (2026-09-20)
Before committing the full 4407-report relabel, ran a 1000-report subset: all 58 gold + 942 stratified on language x finding-count x length (sample vs corpus: language mix .410/.384/.154/.052 vs .411/.382/.155/.052, mean positives 3.60 vs 3.54, median length 974 vs 974). Prompt built from the host's published grading criteria (forum 733343), reports anonymized and shuffled so the labeller was blind to which 58 were gold. 20 batches x 50, Opus-class. **0 parse failures, 1000/1000 rows, no default-collapse** (50/50 unique rows per batch, ~0.5% of cells at 0.5).

**The pilot's 0.916 did NOT reproduce.**

| label table | gold-58 macro AUC |
|---|---|
| current weak (avg of two public sources) | 0.8885 |
| **new relabel** | **0.8997** (+0.011, not the pilot's +0.027) |
| 50/50 blend with current | 0.8976 |
| **per-label pick (new for 8 of 12)** | **0.9121** |

Per-label, the gain is concentrated and partly offset by real regressions:

| big gains | | regressions | |
|---|---|---|---|
| Fracture | 0.815 -> 0.908 (+0.093) | Synovitis | 0.803 -> 0.739 (-0.065) |
| PF OA | 0.893 -> 0.964 (+0.071) | Baker's | 0.945 -> 0.893 (-0.052) |
| Contusion | 0.830 -> 0.870 (+0.040) | Effusion | 0.843 -> 0.820 (-0.024) |
| Lateral OA | 0.808 -> 0.838 (+0.031) | Lateral Meniscus | 0.878 -> 0.870 (-0.008) |

The "under-called labels" hypothesis was **half right**: Fracture was badly under-called and the relabel fixes it (+0.093), but Synovitis got *worse*, not better. Keeping the weak table for the 4 losing labels gives 0.9121; **leave-one-out selection stability is 0.97**, so that label-set choice is not noise-fitting (the AUC itself is mildly optimistic since selection and scoring share the 58).

**Calibration is the real warning.** The new labels systematically under-call on the representative 942 — mean absolute prevalence shift **0.152**:

| | weak | new | gold-58 |
|---|---|---|---|
| Effusion | 0.603 | **0.217** | 0.603 |
| MCL | 0.166 | **0.022** | 0.155 |
| Medial OA | 0.381 | 0.187 | 0.259 |
| PF OA | 0.441 | 0.197 | 0.362 |

The "on the fence -> negative" specificity bar in the prompt pushed probabilities below 0.5 on many true positives. AUC is rank-based so this does not show up in the table above, but training uses these as **soft BCE targets** with a 0.1 mask band, so it would shift both the targets and which cells are supervised. Fix is free and rank-preserving: per-label recalibration to match the weak table's prevalence, which cannot change AUC.

**Cost:** ~2.54M tokens for 1000 reports = **~2540/report**, vs the 1550 estimated from the pilot (+64%). Remaining 3407 reports would cost **~8.7M tokens**.

### Distilling the Opus labels into a free local model — FAILED (2026-09-21)
The 1000 Opus-labelled reports are 1000 report->label pairs, so in principle a cheap local model could learn them and label the remaining 3407 for zero tokens. It does not work: TF-IDF char 3-5 grams (language-agnostic) + per-label Ridge, 5-fold CV over the 1000, reproduces Opus at mean pearson **r = 0.656**, and the distilled labels score **0.8131** on gold-58 — well *below* the 0.8885 weak table we already have (distilled+weak blend 0.8786, also worse). The labels turn on negation, numeric grading thresholds (">50% of fibres", ">=1 cm") and anatomical attribution; bag-of-n-grams cannot represent that from 1000 examples. **Cheap distillation of the label task is dead.**

### eb0h3 control: the epoch question is a plateau, not a peak
`--holdgold`, cache v3, 4349 train / 58 clean gold, 16 epochs, 18.7 min/epoch:

| epoch | 1 | 3 | 5 | **8** | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|
| gold | 0.7358 | 0.8409 | 0.8872 | **0.8986** | 0.8818 | 0.8905 | 0.8825 | 0.8853 |

Epoch 8 is nominally best but sits inside the noise of epochs 5/12/13 — from epoch 5 on there is **no trend**, just a 0.88-0.90 band on 58 studies. The blind 10-epoch choice in the `--final` runs was therefore fine and they were not badly overtrained; **epoch tuning is not a lever.**

Data scaling is confirmed once more: 4349 studies -> gold 0.8986 vs eb0t3's 0.883-0.888 at 3459, i.e. **~+0.012 gold for +25.7% data**, consistent with the 0.917 -> 0.920 LB move from `--final`.

## Levers 1 + 3 started (2026-09-21)

### 3. Hybrid label table applied — free, uses the 1000 reports already paid for
`data/labels/weak_labels_hybrid.csv`, pushed as a new `rsna-knee-labels` version. For the 1000 relabelled studies, the 8 labels where Opus beat the public blend (ACL, MCL, Medial Meniscus, Medial OA, Lateral OA, PF OA, Contusion, Fracture) are replaced; the 4 where it regressed (Lateral Meniscus, Effusion, Synovitis, Baker's) keep the weak values, as do all 3407 unrelabelled studies.

Opus's systematic under-calling is fixed by **rank-preserving quantile mapping** onto the weak table's own per-label marginal — monotone, so gold-58 AUC is unchanged by construction, while the BCE targets and mask band stay in the distribution the model was tuned for:

| label | Opus prevalence | recalibrated | weak |
|---|---|---|---|
| PF OA | 0.197 | 0.450 | 0.455 |
| MCL | 0.025 | 0.188 | 0.162 |
| Medial OA | 0.189 | 0.377 | 0.371 |
| ACL | 0.121 | 0.251 | 0.230 |

gold-58 macro AUC on the relabelled rows **0.8885 -> 0.9090**; supervised cells at `mask_band 0.1` essentially unchanged (0.971 -> 0.972). Corpus-wide the table only differs on 1000/4407 studies, so expect the model effect to be diluted to roughly +0.005 of table quality — likely at or below the LB noise band on its own, which is why it rides along with lever 1 rather than getting its own submission.

### 1. Duplicate-series recovery — the last untouched data lever
`preprocess.py` keeps one series per slot (most files, ties by UID) and discards 3037 of 24371 series (12.5%). New `--alt` mode takes the **second-choice** series per slot where one exists; slots with a single candidate stay byte-identical to the primary. `rsna-knee-cache3alt-shard-{0..4}` building now (CPU, **no weekly quota**, zero tokens).

Consumed as augmentation rather than extra rows: `finetune.py --alt_p <p>` draws each *training* sample from the alt cache with probability p; **eval always uses the primary**, so the gold metric stays comparable to eb0h3. Hazard handled explicitly — `load_cache` globs `**/volumes_*.npy` under `/kaggle/input` and concatenates everything it finds, so with both caches mounted it would have collapsed each study onto its alt row; it now takes `only=`/`exclude=` substring filters and finetune loads the primary with `exclude="alt"`. Backward compatible: with no alt cache mounted the filter matches nothing and behaviour is unchanged.

Control for both is **eb0h3 (gold 0.8986)** — same `--holdgold` split, same cache, clean gold-58.

### k0 / k1: the hybrid labels DO move the model (2026-09-22)
Matched 8-epoch `--holdgold` runs, cache v3, identical args except the label file (eb0h3 is not a valid control here — its 16-epoch OneCycle is mid-anneal at epoch 8):

| epoch | 4 | 5 | 6 | 7 | 8 | best |
|---|---|---|---|---|---|---|
| k0 (weak_labels_avg) | 0.8644 | 0.8794 | 0.8765 | 0.8801 | 0.8789 | 0.8801 |
| **k1 (weak_labels_hybrid)** | 0.8755 | 0.8856 | 0.8892 | 0.8913 | 0.8886 | **0.8913** |
| gap | +0.011 | +0.006 | +0.013 | +0.011 | +0.010 | **+0.011** |

**+0.011 gold, consistent at every epoch from 4 on** — well above the "probably noise" I predicted for a table that differs on only 1000/4407 studies. No train/eval leak: `--holdgold` drops the 58 gold studies from training entirely, so their relabels are never seen. One mild optimism source remains — *which* 8 labels to replace was chosen by looking at gold-58 label AUC — so treat +0.011 as an upper-ish estimate. For scale: +0.012 gold from +25.7% data became +0.003 LB (0.917 -> 0.920).

Implication: the relabel lever is real, and 23% coverage already delivers this. That makes the narrowed full relabel (8 winning labels only, remaining 3407 reports) the obvious next spend if we want more.

### GLM-5.3 as a cheaper labeller — rejected (2026-09-23)
`z-ai/glm-5.3` via NVIDIA NIM (`integrate.api.nvidia.com/v1`), same host-criteria prompt as the Opus run, one report per request, temperature 0 (`.work/relabel/glm_label.py`, scorer `.work/relabel/score_labeler.py`). 58 gold reports: **50 scored, 8 timed out (14%)**, median 1742 completion tokens (it thinks), ~1 h wall clock at 10 concurrent requests.

| | weak | Opus | GLM-5.3 |
|---|---|---|---|
| macro, 12 labels | 0.884 | 0.898 | 0.866 |
| **macro, 8 labels used by the hybrid** | 0.896 | **0.938** | 0.901 |
| Fracture | 0.771 | 0.912 | 0.853 |
| PF OA | 0.900 | 0.963 | 0.897 |
| Lateral OA | 0.807 | 0.837 | 0.779 |

On the labels that carry the k1 gain it recovers ~12% of Opus's improvement over weak (+0.005 vs +0.042) — about half of Opus's Fracture gain, none of the PF OA gain, and a regression on Lateral OA. Also impractical on the free endpoint: the remaining 3407 reports would take ~60 h. **Model quality, not throughput, is the binding constraint on the label lever**: Qwen3-27B (0.890) and GLM-5.3 both land at weak-table level; only Opus has moved it.

Note: the scratchpad is wiped between days. The raw Opus outputs were recovered from the subagent transcripts (Write tool calls) and the id->study index rebuilt from the fixed-seed subset script; verified by Spearman 0.98-0.99 against the recalibrated hybrid table. Everything now lives in `.work/relabel/` (`opus_1000_raw.csv`, `out/`, `CRITERIA.md`, `index.json`).

### k2: duplicate-series recovery stacks on the labels (2026-09-23)
k2 = k1 + `--alt --alt_p 0.5` (each training sample drawn from the second-choice-series cache with p=0.5; eval on the primary). 21.1 min/epoch (vs 19.4 for k1 — reads from two caches).

| epoch | 4 | 5 | 6 | 7 | 8 | best |
|---|---|---|---|---|---|---|
| k0 control (weak labels) | 0.8644 | 0.8794 | 0.8765 | 0.8801 | 0.8789 | 0.8801 |
| k1 + hybrid labels | 0.8755 | 0.8856 | 0.8892 | 0.8913 | 0.8886 | 0.8913 |
| **k2 + alt series** | **0.8894** | **0.9071** | **0.8988** | **0.9076** | **0.9042** | **0.9076** |
| k2 - k1 | +0.014 | +0.022 | +0.010 | +0.016 | +0.016 | **+0.016** |
| k2 - k0 | +0.025 | +0.028 | +0.022 | +0.028 | +0.025 | **+0.027** |

Both levers positive, consistent at every epoch from 4 on, and additive. The alt series was estimated at +0.002-0.004 beforehand and came in ~4x larger. Caveats: 58 studies, one seed per arm, and consecutive epochs of one run are correlated, so this is fewer independent confirmations than the table suggests. Scale reference: +0.012 gold became +0.003 LB last time.

Cache note: the log reports `overlap 4407` — every study has an alt row, but only slots that had 2+ candidate series differ from the primary; the rest are byte-identical, so alt_p=0.5 is a no-op for them.

## hyb2x submission — offline gain did NOT transfer (2026-09-23)
`rsna-knee-multi-submit-hyb2x` v1 = hyb2f's recipe (2 EffB0 on all 4407, dual head from one pass, w .75/.25) with both new levers: hybrid labels + alt-series augmentation (p=0.5), 8 epochs. Members `ft-eb0x2` (v2+v2alt) / `ft-eb0x3` (v3+v3alt), heads `fhead-eb0x{2,3}fin`. Dry run clean (3 studies, 24.7 s vs hyb2f 29.8 s — same runtime class); predictions moved mainly on relabelled labels (e.g. Medial Meniscus 0.33 -> 0.73 on one study).

| id | notebook | offline evidence | public LB |
|---|---|---|---|
| 56370776 | hyb2f | — | 0.920 |
| **56501978** | **hyb2x** | k0 -> k2 **+0.027 gold** | **0.920** |

**+0.027 on gold-58 became +0.000 on the public LB** (to the displayed 3 decimals). What this says about the yardstick:
- gold-58 is small, deliberately non-random (ACL 41% vs ~20% corpus), and was *used to choose* which 8 labels to replace — so the label arm was partly selected on the metric it was scored on.
- k0/k1/k2 were one seed each; the "consistent at every epoch" pattern came from correlated epochs of single runs, which is weaker evidence than it looked.
- The one earlier data point (+0.012 gold -> +0.003 LB) made the transfer ratio look usable; it was n=1.

**Implication: gold-58 cannot resolve changes of this size, and should not be used to justify further spend** (in particular the ~3-9M-token full relabel). Any future lever needs either a large offline effect or an LB test. Runtime is unchanged, so hyb2x and hyb2f are interchangeable for the efficiency track; at the deadline, pick one deliberately (hyb2x trains on more/cleaner signal and *might* generalise better on private, but there is no evidence for that).

## Leaderboard-direct tests: flip TTA and 4-member (2026-09-24)
No retraining; existing members only. `infer_multi.py` gained `FLIP` (build with `build_and_push_multi.py <sfx> --flip ...`): each member also runs on `x.flip(-1)` (matching training's `v[..., ::-1]`), each head is applied per view and its logits averaged (the WNN head is non-linear, so average after the head). With FLIP off the path is identical to before.

| id | notebook | change | public LB | est. runtime | E (maxAUC 0.957) |
|---|---|---|---|---|---|
| 56501978 | hyb2x | — | 0.920 | ~15.0 min | **-1.9852** |
| 56520012 | hyb2xf | + flip TTA | 0.921 | ~18.8 min | -1.9803 |
| 56520013 | hyb4fx | eb0f2+eb0f3+eb0x2+eb0x3 | **0.922** | ~19.6 min | -1.9810 |

Break-even for either was ~0.924; they gave +0.001 / +0.002 — inside the noise and **worse on efficiency**. Ensembling and TTA are saturated with these backbones, consistent with cnn2 -> cnn4 (+0.001) on 09-12.

**Selection trap (again):** the efficiency LB takes the best *public* score, so it will now show hyb4fx (0.922, slower, worse E) — expect a few ranks of drift at the next refresh. Prize eligibility is the 2 submissions selected at the deadline: pick **hyb2x (or hyb2f)** for efficiency and **hyb4fx** as the best raw score.

## Local GPU training (2026-09-24)
Hardware: RTX PRO 6000 Blackwell 96 GB. Data: v3 cache pulled to `.work/cache3z/` as per-study zstd (`scripts/fetch_cache.py`, resumable signed-URL curl; 69 GB raw -> **27 GB**, 2.45-2.49x, every shard spot-verified byte-identical). Env: `.work/gpuenv` (torch 2.14 cu130; the project venv stays CPU-only). Trainer: `scripts/train_local.py` — mirrors finetune.py's pipeline (slots, triplet windows, jitter/flip/roll, masked BCE, fold/holdgold/final splits), bf16, swappable torchvision backbones, exports backbone/head/geometry + preds for every study.

Throughput (batch 8 studies, bf16, warm-up excluded; data loader wait <=1%):

| backbone | studies/s | min/epoch (4349) | peak mem |
|---|---|---|---|
| EffB0 (channels_last) | 33.7 | 2.2 | 38 GB |
| EffB0 (no channels_last) | 20.2 | 3.6 | 38 GB |
| EffNetV2-S | 19.8 | 3.7 | 66 GB |
| ConvNeXt-Tiny | 19.1 | 3.8 | 52 GB |

~9x a Kaggle T4 for B0 (19-20 min/epoch there). First bench pass mis-reported ~19 min/epoch for B0 because cuDNN autotuning was inside the timed window — bench now excludes 5 warm-up steps.

**Sanity check — local reproduces Kaggle.** `b0_hold` = same recipe as k0 (EffB0, --holdgold, weak labels, 8 ep, 8 studies/step):

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| k0 (Kaggle) gold | 0.7659 | 0.8307 | 0.8551 | 0.8644 | 0.8794 | 0.8765 | 0.8801 | 0.8789 |
| b0_hold (local) gold | 0.7754 | 0.8317 | 0.8561 | 0.8684 | 0.8898 | 0.8832 | 0.8874 | 0.8845 |

Final loss 0.4627 vs 0.4647. 20 min vs ~2.8 h.

### Teacher shoot-out, fold 0 (local, 8 ep, weak labels)
| backbone | val-890 | gold-58 | final train loss |
|---|---|---|---|
| EffB0 | 0.8732 | 0.8860 | 0.4616 |
| EffNetV2-S | **0.8797** | 0.8738 | 0.4430 |
| ConvNeXt-T | 0.8749 | 0.8816 | 0.4595 |
| B0 + V2-S (logit mean) | 0.8842 | 0.8892 | |
| B0 + ConvNeXt | 0.8814 | 0.8948 | |
| V2-S + ConvNeXt | 0.8841 | 0.8869 | |
| **B0 + V2-S + ConvNeXt** | **0.8858** | **0.8939** | |

Bootstrap on val-890 (300 resamples): V2-S - B0 = +0.0060 [95% CI +0.0004, +0.0115] (borderline); **3-arch ensemble - B0 = +0.0123 [+0.0083, +0.0165]**. No single bigger backbone is a big step (V2-S fits the train set far better — loss 0.443 — for a small val gain, pointing at the labels as the ceiling), but architecture diversity is: the 3-arch ensemble is the first offline gain this week with a CI clearly above zero on the 890-study split, and gold agrees in sign. **Teacher = 3-arch ensemble**; needs folds 1-4 of each arch (~5 GPU-h) for out-of-fold soft labels (`scripts/assemble_oof.py`), then a B0 student via `train_local.py --teacher`.

### Overnight 5-fold teachers + first distilled student (2026-09-24/25, local)
`.work/runs/queue2.sh` (watchdog: 15-min log silence -> kill process group + retry x3; tested on a deliberately hanging fake job). 12 fold runs + OOF assembly + student, 23:00 -> 04:29 EDT, every job first attempt, no hangs.

Per-fold val (weak labels, ~870-890 studies each):

| fold | B0 | V2-S | ConvNeXt-T |
|---|---|---|---|
| 0 | 0.8732 | 0.8797 | 0.8749 |
| 1 | 0.8819 | 0.8911 | 0.8841 |
| 2 | 0.8745 | 0.8855 | 0.8776 |
| 3 | 0.8705 | 0.8798 | 0.8784 |
| 4 | 0.8779 | 0.8823 | 0.8780 |

V2-S wins on every fold (+0.004 to +0.011 over B0). OOF over all 4349 pool studies vs weak: B0 0.8755, **V2-S 0.8836**, ConvNeXt 0.8783. Teacher = logit mean of the three OOF sets (`.work/runs/oof_teacher3.npz`).

**Student `stu_b0_f0_a05`** (EffB0, fold 0, target = 0.5*weak + 0.5*teacher where weak is confident, teacher alone where masked):

| fold-0 | val-890 | gold-58 |
|---|---|---|
| plain B0 | 0.8732 | 0.8860 |
| 3-arch teacher | 0.8858 | 0.8939 |
| **B0 student** | **0.8912** | **0.8942** |

Caveat: student > teacher on val is a red flag for leakage — the soft labels for the student's training studies come from fold models that (for 4 of 5 folds) trained on fold-0's val labels, so val is optimistic by an unknown amount. gold-58 is leak-free (no teacher ever trained on gold) and agrees in sign (+0.008) but is noisy. The LB is the clean test; the student costs no extra runtime.

## BUG: v3/v4 members were decoded with the v2 geometry at inference (found + fixed 2026-09-25)
`infer_multi.geometry_key()` mapped every 256-px cache to (resize 320, centre-crop 256) — the **v2** recipe. The v3 cache (and v4) was built with a **150 mm physical crop via PixelSpacing, then resize** (`preprocess.mm_crop`). So at test time every v3-trained member saw the central 80% of the scanner FOV (140-190 mm, median 161) instead of a fixed 150 mm window — zoom and framing varying per scanner. Affected LB entries: **every submission containing eb0t3/eb0L3/eb0f3/eb0x3** (hyb2f, hyb2x, hyb4fx, hyb2xf, cnn4, ...). The old byte-identical verification (`rsna-knee-verify-multi`) predates v3, which is how it slipped through.

Fix: geometry key is now `(resize, crop, depth, crop_mm)`; (256, 48) and (384, 32) caches decode via a port of `preprocess.mm_crop` + `preprocess.resize` (INTER_AREA shrinking / INTER_LINEAR enlarging); an explicit `cropmm` in geometry.json overrides. Verified by `rsna-knee-verify-v3` (CPU) running the patched decoder on 12 training studies x 5 series against cache2/cache3 shard 0:

| path | pixels identical | mean abs diff |
|---|---|---|
| v2 (unchanged) | 100% | 0 |
| **v3 fixed** | **100%** | **0** |
| v3 as decoded before the fix | 17.6% | 28.1 / 255 |

Clean LB test available: hyb2x with only the decoder changed.

### First student submission (2026-09-25)
`rsna-knee-multi-submit-stu3` v1 (56547346): 2x EffB0 students (seeds 0/1), trained locally on all 4407 with the 3-arch teacher's OOF soft labels (alpha 0.5), both on the **v3** cache, local features + WNN heads (`scripts/extract_local.py`, `scripts/head_local.py`; extraction verified to reproduce training preds at corr 0.99989), uploaded as private datasets `rsna-knee-stu3-s{0,1}` (`scripts/package_model.py`, builder `ds=` slugs), **fixed v3 decoder**. Dry run 26.6 s on 3 studies (one geometry decoded instead of two).

| id | notebook | public LB |
|---|---|---|
| 56501978 | hyb2x (v2 + v3 members, old decoder) | 0.920 |
| **56547346** | **stu3** (2 v3 students, fixed decoder) | **0.919** |

No gain. Confounded — three things changed vs hyb2x at once: (1) distillation (val gain was leak-inflated), (2) both members on v3 instead of a v2+v3 pair (less member diversity), (3) decoder fix. `hyb2xv` (hyb2x models, decoder fix only; dry run clean) would isolate (3).

### How much did the decoder bug cost? (simulated, 2026-09-25)
Recreated the pre-fix view from the v3 cache per series (central 0.8*FOV from PixelSpacing x rows/cols, which lies inside the 150 mm window for 94% of series; clipped for the other 6%), resized back to 256 and percentile-renormalised, then scored b0_f0 on its held-out fold. The correct-framing path reproduces the run's own val exactly (0.8732), so the harness is sound.

| b0_f0 (v3) | val-890 | gold-58 |
|---|---|---|
| correct 150 mm framing | 0.8732 | 0.8860 |
| old decoder framing (simulated) | 0.8700 | 0.8943 |

~-0.003 val per v3 member (median FOV 160 mm -> old view ~128 mm, a ~17% zoom); in a 2-member blend with one v3 member that is ~-0.001 to -0.002 — at the LB's rounding/noise level. Not simulated: aspect distortion on the 8% non-square series, clipping on the 6% wide ones, so the real cost may be a little larger. Conclusions: the fix is right and stays; hyb2xv would most likely read 0.920/0.921, too small to be worth a slot as a test; and the fix does not explain stu3's 0.919.

## De-confounding the student on Kaggle: stx = hyb2x + teacher (launched 2026-09-27)
stu3 (0.919) changed five things vs hyb2x at once (distillation; weak instead of hybrid labels; no alt-series aug; v3+v3 instead of a v2+v3 pair; the decoder fix). stx changes **one**: hyb2x's exact recipe (EffB0, `--final`, 8 ep, triplets, hybrid labels, alt_p 0.5, v2+v2alt and v3+v3alt) with the 3-arch teacher's soft labels (alpha 0.5, same rule as train_local.py; gold rows keep gold labels). Trained on Kaggle T4 because the local GPU was busy.
- `finetune.py` gained `--teacher/--alpha` (ported from train_local.py); `build_and_push_ft.py` gained `--teacher=<user/dataset>` (mounts the dataset, passes its single .npz). Teacher uploaded as private dataset `ohioboy/rsna-knee-teacher3` (oof_teacher3.npz, 4407 studies).
- Kernels `rsna-knee-ft-eb0sx2` / `-eb0sx3` (ARGS byte-identical to eb0x2/eb0x3 + `--teacher`), then `.work/runs/kchain_stx.sh` (detached; status in `.work/runs/kchain_stx.status`) runs feats -> WNN head (hyb2x's head args) -> `rsna-knee-multi-submit-stx` dry run (fixed decoder). Clean baseline for the comparison is `hyb2xv` (hyb2x + decoder fix only), submitted 2026-09-27 as **56614747** (dry run: v2 member decoded (320, 256, 40, 0), v3 member (256, 0, 48, 150), 25.0 s on 3 studies vs hyb2x 24.7 s). **Public LB 0.920** = hyb2x: the decoder fix is invisible at 3 decimals, as simulated (~0.001-0.002). Same runtime class and correct decoding, so hyb2xv supersedes hyb2x as the efficiency pick at the deadline.
- Chain finished 17:31 EDT, no retries. Both members: `distillation: ... supervised cells 0.972 -> 1.000`, train 4407, alt cache overlap 4407; final loss 0.4825 (sx2) / 0.4834 (sx3), 19.5 / 21.3 min per epoch on T4, ~40 min GPU queue first (logs are invisible until a kernel completes). WNN heads trained on 4407 x (5,16,1280) features. Dry run: geometries (320,256,40,0) + (256,0,48,150), 27.7 s on 3 studies; predictions corr 0.875 with hyb2xv (mean |diff| 0.069).
- Submitted `rsna-knee-multi-submit-stx` v1 as **56619819**: **public LB 0.922** vs hyb2xv 0.920 with distillation the ONLY change -> **+0.002 at unchanged runtime** (~15 min class). Ties hyb4fx (0.922, ~19.6 min), so stx strictly dominates it on efficiency and is the new efficiency pick. Caveat: +0.002 is the size we called noise for flip TTA/hyb4fx; but it is the first single-variable test of the teacher and agrees in sign with fold-0 val (+0.018, leak-inflated) and gold-58 (+0.008). Reading: distillation transfers; teacher quality is now the lever.

## Overnight 2026-09-27/28: second machine + proxy loop
**DGX Spark** (ssh `spark`, GB10, aarch64) set up as a second trainer: `~/Projects/rsna-knee` (rsync mirror of this repo) + `.venv` torch 2.14 cu130. EffB0 fwd+bwd 474 img/s at 256 px (~5.9 studies/s, ~5.7x slower than the desktop RTX PRO 6000, ~1.6x a T4). Desktop -> Spark over Wi-Fi is ~2 MB/s, so caches go Kaggle -> Spark directly (~65 MB/s) with `scripts/fetch_to_remote.py` (signed URLs minted on the desktop; token stays here) + `FETCH_PREDOWNLOADED=1 scripts/fetch_cache.py`. Desktop GPU is off-limits while the MDP vLLM benchmarks run.

**Proxy ("world model") for teacher/student decisions** — `scripts/eval_member.py <fold run>`: scores a fold-k run on its held-out fold alone and as an extra member of the existing teacher ensemble (logit mean; other members' fold-k rows come from their OOF npz, so leak-free), with a study-level bootstrap CI. Check: reproduces the recorded fold-0 numbers exactly (B0 0.8732, V2-S 0.8797, ConvNeXt 0.8749, 3-arch 0.8858). Scale of the effects it has to resolve: adding B0 as the 3rd member was worth only **+0.0016 [+0.0002, +0.0035]**, so a 4th architecture is probably worth ~+0.001 — not the best use of a slow box. Student runs on fold 0 are leak-inflated in absolute terms (teacher OOF for their training studies came from models that saw fold-0 labels) but share that bias, so they are used only for *ranking* recipes, and the ranking is checked against LB pairs (stx alpha .5 = 0.922 vs sta8 alpha .8 = ?).

Forum signal (read 2026-09-27): the 0.942 team says OOF pseudo-labels "have been pretty well correlated with LB"; 0.936 credits "training longer with more regularization"; a team stuck at 0.924 found attention/top-k pooling, mixup, EMA, bigger backbones and slice sweeps all inside noise. We already sort slices physically and crop 150 mm (v3).

| candidate | where | proxy | LB | decision |
|---|---|---|---|---|
| stx: hyb2x + teacher, alpha .5 | Kaggle | — | **0.922** (+0.002 vs hyb2xv) | new efficiency pick |
| sta8: same, alpha .8 | Kaggle (`kchain_student.sh eb0sa2 eb0sa3 sta8`) | (see stu_f0_a08) | **0.920** (56634272) | **alpha .5 stays.** -0.002 vs stx |
| stu_f0_a05r: replica of the desktop baseline stu_b0_f0_a05 (same seed + split; GPU/augmentation randomness only) | Spark | val 0.8917 / gold 0.8965 (desktop: 0.8912 / 0.8942) | — | **noise floor: val +-0.0005, gold +-0.0023** |
| stu_f0_a08: B0 fold-0 student, alpha .8 | Spark `sparkq1.sh` | val **0.8976** (+0.006 vs a05 pair) / gold 0.8904 (-0.004 to -0.006) | — | proxies DISAGREE; val is expected to inflate with alpha (more imitation of a teacher that saw fold-0 labels), gold is leak-free but +-0.002 noisy -> the LB (sta8) decides, and calibrates which proxy to trust |
| stu_f0_e16: B0 fold-0 student, 16 epochs | Spark `sparkq1.sh` | val **0.8965** (+0.005 vs 8-ep pair) / gold **0.8983** (+0.002..+0.004; last-5-epoch gold 0.8943-0.8988, mean ~0.8964 = the 8-ep replica) | — | **inconclusive, maybe slightly +**: val is the leak-biased yardstick (longer fitting of soft labels = more imitation), gold is within its +-0.0023 noise. Only an LB pair can decide: ~6.7 h on the Spark (2 x 16 ep x 12.5 min) or ~12 GPU-h on Kaggle. Loss still falling at ep 16 (0.4734). |
| stxdh: stx backbones, WNN heads re-trained on the distilled targets (hybrid+teacher a.5, mask_band 0; were weak_labels_avg) — zero runtime change, CPU-only heads | Kaggle (`kchain_stxdh.sh`; `build_and_push_head.py --targets=ohioboy/rsna-knee-targets:targets_hyb_t3_a05.csv`) | none (backbones are --final) | submitted **56633245** (dry run: corr 0.9998 with stx, mean |diff| 0.0033; v1 died on the flat-mount bug) | **0.922** = stx | tie: WNN-head distillation is invisible at 3 dp (25% weight, tiny prediction change). Keep it (free, fully-distilled hybrid) but it is not a lever |

### Kaggle mount layout is NOT stable (found 2026-09-28 03:21)
`rsna-knee-multi-submit-stxdh` v1 got the **flat** layout (`/kaggle/input/rsna-knee-ft-eb0sx2/...`, competition at `/kaggle/input/rsna-knee-abnormality-detection`) while stx two hours earlier got the nested one (`/kaggle/input/notebooks/ohioboy/...`, `/kaggle/input/competitions/...`). Model/wheel lookups already tried both, but `ROOT` only globbed `/kaggle/input/*/rsna-knee-abnormality-detection` with a hard-coded nested fallback -> `FileNotFoundError: .../competitions/rsna-knee-abnormality-detection/test.csv`. Fixed in `infer_multi.py`, `infer_feat.py`, `infer_ens.py`, `infer.py`: pick the first candidate (nested glob, flat, nested fallback) that contains `test.csv`. Scored submissions were unaffected (they ran nested), but a scoring rerun that landed on the flat layout would have failed. **Second instance (2026-09-28 16:56):** `extract_feats.py` found the fine-tuned backbone only via `/kaggle/input/*/*/*/<bb>_imagenet.pt` -> `feats-effb0ft-eb0se2` died on a flat mount; fixed (nested + flat, assert exactly one), and `build_and_push_ft.py`'s ImageNet-weights lookup likewise (on a flat mount it had silently fallen back to the torchvision download — same weights, so past runs are fine).

**Proxy calibration (the WMRL-style check), 2026-09-28 04:50:** alpha .8 vs .5 — fold-0 val (leaky) **+0.006**, gold-58 (leak-free) **-0.004..-0.006**, public LB **-0.002**. The val proxy is biased in exactly the predicted direction: more imitation of a teacher whose soft labels encode fold-0 labels inflates fold-0 val. So for any knob that changes how strongly the student follows the teacher (alpha, epochs under distillation, temperature), **fold-0 val of a student is not a usable yardstick**; gold-58 agreed in sign here but is +-0.002 noisy (replica pair: 0.8942 / 0.8965). A leak-free student proxy needs a nested teacher (teacher OOF for the fold-0 training studies from models that never saw fold 0: 3 archs x 4 inner folds ~4 h on the desktop GPU). The teacher-side proxy (`eval_member.py`) is unaffected — it only uses leak-free OOF rows.

### Spark as a student factory (prepared 2026-09-28 05:40)
Caches on the Spark (`~/Projects/rsna-knee/.work/`): `cache3z` (v3), `cache2z` (v2), `cache2altz`, `cache3altz` (second-choice series), each 4407 studies, fetched Kaggle -> Spark in ~16 min per cache. `train_local.py` gained `--alt_cache/--alt_p` (finetune.py's alt-series augmentation; train reads only — verified 21/40 alt reads at p .5, 0/40 at eval). So the exact stx recipe runs on the Spark without Kaggle GPU quota:
`train_local.py --arch effb0 --final --epochs E --batch 8 --workers 12 --cache .work/cache2z --alt_cache .work/cache2altz --alt_p 0.5 --weak data/labels/weak_labels_hybrid.csv --teacher .work/runs/oof_teacher3.npz --alpha 0.5` (and the v3 twin), then `extract_local.py` + `head_local.py` + `package_model.py` -> `build_and_push_multi.py ... both:ds=<slug>:ds=<slug>:0.75:0.25`. Cost on the Spark: ~12.5 min/epoch on 4407 studies -> ~1.7 h per 8-epoch member, ~3.3 h per 16-epoch member.

## Round-2 teacher (started 2026-09-28 08:29)
Everything so far changed the *student*; the teacher is still round 1 (3 archs x 5 folds on weak_labels_avg; OOF 0.8894 vs weak on the pool, **0.9019 on gold-58**). Round 2 retrains the same 15 fold runs (same archs, folds, 8 epochs, batch 8) on the stx target: **hybrid labels + round-1 teacher soft labels, alpha .5** — i.e. upgrades "teacher on hybrid labels" and "OOF pseudo-label iteration" together. Split: desktop RTX PRO 6000 `.work/runs/queue_t2.sh` (V2-S f0-4, ConvNeXt f0-4, B0 f3-4; yields the GPU if an MDP vLLM server appears), Spark `sparkq_t2.sh` (B0 f0-2), then `assemble_oof.py` x3 -> `oof_teacher_r2.npz` and `scripts/compare_teachers.py` (gold-58 paired bootstrap; pool metrics are leak-biased for round 2 and printed only for reference). Gold resolves only ~+-0.008 between teachers (V2-S alone vs the 3-arch teacher: +0.0068 [-0.0007, +0.0152]), so the verdict is the LB of a student distilled from it (stx recipe with oof_teacher_r2) vs stx 0.922. Desktop disk is 97% full -> the v2/alt caches stay on the Spark only; the round-2 student trains on the Spark or Kaggle.
- 11:00: desktop finished V2-S f0-4 (fold val 0.8978-0.906, leak-biased vs round-1 V2-S 0.8797-0.8911). ~11:15 the **Spark dropped off the network** (no ARP) mid B0 f0-2 -> `queue_t2b.sh` takes over when queue_t2 reaches its Spark wait: pulls any finished Spark fold if it is back, else trains B0 f0-2 on the desktop (+~1 h, teacher ~15:10).
- 11:17: **ste16** launched on Kaggle (user OK): stx recipe with `--epochs 16` only (`kchain_student.sh eb0se2 eb0se3 ste16`), ~12 GPU-h -> leaves ~4-5 GPU-h this week, so the round-2 *student* must train on the Spark (only machine with the v2/alt caches; desktop disk is full).
- 11:40: desktop disk freed by the user (211 GB) -> v2/v2alt/v3alt caches fetched to the desktop too. **Round-2 student moves to the desktop** (`.work/runs/queue_s2.sh`, starts when the caches + `oof_teacher_r2.npz` exist): s2_v2/s2_v3 = stx recipe distilled from the round-2 teacher; **s1_v2/s1_v3 = the same recipe from the round-1 teacher trained on the same machine** (control: isolates the teacher from the Kaggle-vs-desktop difference that confounded stu3). Each -> extract_local + head_local + package_model -> submit kernels `str2` / `str1` (dry runs; pushes retry while ste16 holds both Kaggle GPU sessions).
- 12:56: desktop GPU went back to the user's MDP quality benchmarks (the guard's two YIELDs were real MDP starts or MDP-session commands; guard since tightened to vLLM server/engine, the `bash benchmarks/` driver — it waits for GPU < 50 C before starting vLLM, so a running training job would block it — an mdp container, or any foreign process holding >4 GB VRAM). Desktop queues stopped; desktop GPU off-limits until the user frees it.
- **First leak-free read on round 2 (gold-58):** V2-S r1 0.8951 -> **r2 0.8999** (+0.0048, 95% CI [-0.003, +0.013], P 0.88; pool OOF 0.8836 -> 0.9024 but leak-biased); ConvNeXt folds 0-1 (2-model mean) r1 0.8906 -> **r2 0.8997** (+0.009). Both archs move the right way. V2-S r2 alone ~ the whole round-1 3-arch teacher (0.9019).
- 13:04: Spark (back since ~11:27; its B0 f1 was lost mid-run) finishes the teacher: `sparkq_t2c.sh` = ConvNeXt f2-4 -> 2-arch teacher `oof_teacher_r2v.npz` (V2-S r2 + ConvNeXt r2; B0 added only +0.0016 as a 3rd member in round 1) -> B0 f1-4 -> 3-arch `oof_teacher_r2.npz`, each compared with round 1.
- 13:20: Spark ConvNeXt pace ~20 min/epoch (2.7 h/fold). Queue reordered (`sparkq_t2d.sh`, adopted the running ConvNeXt f2): ConvNeXt f2-4 (~21:15) -> teacher r2v -> **round-2 student pair s2v_v2/s2v_v3** (stx recipe on the Spark, ~3.4 h) -> **control pair s1_v2/s1_v3** (round-1 teacher, same machine) -> B0 f1-4 -> 3-arch r2. Desktop side: `spark_student_submit.sh` (x2) pulls each finished pair, packages it (`rsna-knee-s2v-v2` ...), pushes submit kernels `str2v` / `str1` and waits for the dry run.
- 14:34: v2/v2alt/v3alt caches now also on the desktop (4407 each, 82 GB; 125 GB left) -> if the desktop GPU frees up, it can take the student/control pairs (~20 min per member there vs ~1.7 h on the Spark).

## Scoring-box timing: inference is DECODE-bound, extra members are ~free (2026-09-28)
`rsna-knee-timing-t4x2` (`kaggle/infer/build_and_push_timing.py` = infer_multi.py's loaders/decoder + `timing_multi.py`; same `NvidiaTeslaT4` shape as the submit kernels). Members: stx pair (eb0sx2/eb0sx3) + hyb2x pair (eb0x2/eb0x3), both heads; V2-S / ConvNeXt-T random-init (speed only). Each config = its own random cold subset of 120 train studies, 4 decode workers, both geometries decoded.

Box: **2x Tesla T4** (we only ever used cuda:0), 4 vCPU (2 cores HT, Xeon 2.0 GHz).

| pure GPU per member (fp16, 80 images) | ms/study | min per 1532 |
|---|---|---|
| EffB0 | 73.8 | 1.9 |
| EffNetV2-S @256 | 148.8 | 3.8 |
| ConvNeXt-T @256 | 120.8 | 3.1 |

| end-to-end config | s/study | min / 1532 | main loop idle, waiting on decode |
|---|---|---|---|
| decode only | 0.825 | 21.1 | 100% |
| 1x B0 | 0.872 | 22.3 | 88% |
| stx 2x B0, 1 GPU | 0.849 | 21.7 | 80% |
| 4x B0, 1 GPU | 0.876 | 22.4 | 62% |
| stx + V2-S, 1 GPU | 0.892 | 22.8 | 63% |
| stx + ConvNeXt, 1 GPU | 0.843 | 21.5 | 65% |
| stx 2x B0, 2 GPUs | 1.015 | 25.9 | 76% |
| 4x B0, 2 GPUs | 0.854 | 21.8 | 63% |
| stx + V2-S, 2 GPUs | 0.814 | 20.8 | 64% |
| stx + ConvNeXt, 2 GPUs | 0.931 | 23.8 | 62% |
| stx 2x B0, 1 GPU (repeat) | 0.792 | 20.2 | 79% |

Reading:
- **Runtime = DICOM decode.** Every config sits within the subset noise (identical stx config: 0.849 vs 0.792, ~7%) of decode-only. Even 4 B0 members leave the GPU loop waiting on decode 62% of the time, so members hide behind decoding until member time approaches ~0.8 s/study (~10 B0-equivalents).
- **The old additive cost model was wrong.** It charged +1.9-2.3 min per member and +3.8 min for flip TTA; the real marginal cost is ~0 (unresolvable, < ~1.5 min). So hyb4fx (0.922) and hyb2xf (0.921) were NOT slower than hyb2x — they were rejected on a cost that does not exist. Adding members / architectures / flip TTA is cheap; the budget constraint is decode throughput.
- 2 GPUs do not help while decode-bound (they will once members exceed ~0.8 s/study).
- Decode ran 0.825 s/study here vs 0.464 in the old `rsna-knee-timing` (first 60 sorted studies, not random) -> our scored run is probably ~20-22 min, not ~15. Decode speed is now the real runtime lever: 0.01 AUC = 11.9 min, so halving decode would be worth ~0.009 AUC.

## ste16: 16-epoch student = **0.925** (2026-09-28 18:24) — new best, runtime-neutral
`rsna-knee-multi-submit-ste16` v1 (56653286): stx recipe with `--epochs 16` only (members `ft-eb0se2` / `ft-eb0se3`, final loss 0.4710 / 0.4716 vs ~0.49 at 8 ep; heads `fhead-eb0se{2,3}fin`). Dry run 27.5 s (same class as stx), corr 0.89 with stx.

| id | notebook | change | public LB |
|---|---|---|---|
| 56619819 | stx | teacher3, alpha .5, 8 ep | 0.922 |
| **56653286** | **ste16** | same, **16 ep** | **0.925** |

Under distillation the student keeps improving with longer training (the hard-label recipe plateaued at ep 5-8, 2026-09-17) — the "patient teacher" effect; the fold-0 gold hint (+0.002, inside noise) was right in sign, the LB gave +0.003. **New efficiency pick: ste16.** Loss still falling at ep 16 -> 24 epochs is the next cheap student test. All further students use 16 epochs.

## Architecture-diverse students: inference support + tonight's plan (2026-09-28 ~21:00)
Motivation: inference is decode-bound (section "Scoring-box timing"), so extra members up to ~10 B0-equivalents cost ~no runtime, and architecture diversity was the biggest offline gain (3-arch teacher +0.012 val over B0). Round-2 teacher, partial read on gold-58 (9 matched fold models): **round 2 better in 8/9 folds, +0.013 avg per model, but the 9-model ensemble only +0.0028** [-0.0041, +0.0098], P 0.78 — each r2 model imitates the r1 ensemble, so the models improve but become more alike. Expect the r2 student ~ ste16; shipping diverse architectures at inference is the bigger lever.
- `infer_multi.py`: new `build_backbone()` removes the classifier **exactly as training** (resnets lose fc, effnets their final Linear, **ConvNeXt keeps LayerNorm2d + Flatten** — the old code dropped the whole classifier and every `classifier.*` weight, which would have silently broken ConvNeXt) and adds `effv2s` / `convnext_t`. Verified on CPU with real fold models: train_local Net vs build_backbone + inference pooling + CNN head, max |logit diff| ~1e-6 for ConvNeXt, V2-S and B0 (regression), corr >= 0.9993 with each run's own preds; fp16 (Kaggle) vs fp32 for ConvNeXt: max logit diff 0.0008, prob diff 0.0002.
- GPU sharing: the MDP session ("MDP public release preparation") agreed to the lease file `/home/nathan/.gpu-lease`; its GPU work ends ~22:30.
- Desktop `queue_d1.sh` (after the MDP lease + 10 quiet min; own lease per step): s2v16_v2/v3 (B0, teacher r2v) -> `str2v16` dry run; s1e16_v2/v3 (B0, teacher3 = local ste16 replica) -> `str1e16`; cnx16_v2/v3 (ConvNeXt-T), vs16_v2 (V2-S) packaged for the ensemble. Spark `sparkq_t2f.sh`: ConvNeXt f4 -> teacher r2v -> vs16_v3 (V2-S) -> B0 r2 folds.
- **2026-09-29 04:40: overnight stall.** The Spark was cleanly powered off at 21:32 (systemd poweroff; another local account, `sparkle5`, has a desktop session there) at epoch 8/8 of round-2 ConvNeXt f4, and came back at 04:33. The desktop queue d1 waited all night for the teacher, so the desktop GPU sat idle after the MDP lease cleared (~22:30). Fix: `queue_d2.sh` trains ConvNeXt f4 on the desktop (~30 min), assembles `oof_teacher_r2v.npz` locally, then runs the d1 student plan. Lesson: don't put a single-machine dependency on the Spark in the critical path; it can be switched off by someone else.
- **05:11 teacher r2v assembled on the desktop** (V2-S r2 + ConvNeXt r2, 5 folds each; ConvNeXt f4 30 min here): gold-58 **0.9019 (round 1, 3 archs) -> 0.9040** (+0.0021, 95% CI [-0.0055, +0.0097], P 0.70); ConvNeXt r2 alone 0.9040 on gold; logit corr with round 1 0.9845. Per label mostly up (MCL +0.020, PF OA +0.011, Effusion +0.008), Lateral OA -0.018. Modest, as the partial read predicted. Students (queue_d2) started 05:11.
- **07:17 str2v16 = 0.924** (56672783): ste16 recipe (B0 x2, 16 ep, v2+v2alt / v3+v3alt, hybrid, alpha .5) distilled from teacher r2v, **trained on the desktop** (train_local, packaged datasets `rsna-knee-s2v16-v{2,3}`); dry run 28.4 s, corr 0.87 with ste16. vs ste16 0.925 (round-1 teacher, Kaggle-trained) — confounded by platform; the control **str1e16** (round-1 teacher, desktop-trained) separates teacher from platform.
- **08:55 str1e16 (control) = 0.923** (56675492): ste16's exact recipe + round-1 teacher, trained on the desktop. Dry run corr with ste16 only 0.88 (same recipe/teacher, different platform+seed).

| id | teacher | trained on | public LB |
|---|---|---|---|
| 56653286 ste16 | round 1 (teacher3) | Kaggle (finetune.py) | 0.925 |
| 56675492 str1e16 | round 1 (teacher3) | desktop (train_local) | 0.923 |
| 56672783 str2v16 | round 2 (r2v) | desktop (train_local) | 0.924 |

**Readings:** (1) teacher r2v vs teacher3 on the same platform: **+0.001 — noise**; round 2 is not a lever at the LB's resolution. (2) **Replica noise of a 2-member entry is ~0.002** (ste16 vs str1e16 differ only by training run/platform) — the LB cannot resolve single-entry differences below ~0.002, so ste16's 0.925 is partly a lucky draw and the ste16-vs-stx +0.003 is only just above replica noise (fold-0 gold pointed the same way). (3) Therefore **ensembling replicas is the robust move**: B0 students from ste16 + str1e16 + str2v16 (6 members, decode-bound so ~free), then add the architecture-diverse students (cnx16, vs16) as they finish.

## Ensembles of 16-epoch students (2026-10-02)
All members: ste16 recipe (16 ep, --final, v2+v2alt / v3+v3alt, hybrid labels, alpha .5, dual head CNN .75 + WNN .25). Desktop-trained students packaged as datasets `rsna-knee-{s1e16,s2v16,cnx16,vs16}-v{2,3}`. ConvNeXt/V2-S inference via the new `build_backbone()` (verified 2026-09-28).
- **ens6** (`multi-submit-ens6` v1): 6x B0 = ste16 + str1e16 + str2v16 pairs — replica averaging. Dry run 28.0 s / 3 studies (same as a 2-member entry).
- **mix6** (`multi-submit-mix6` v2): 2x B0 (ste16) + 2x ConvNeXt-T (cnx16) + 2x EffNetV2-S (vs16), equal weight per member = per arch. Dry run 41.4 s / 3 studies (one-off load/autotune of the bigger nets; per-model T4 timings put the full test at ~14-16 min GPU, under the ~21 min decode). corr 0.95 with ens6.

| id | entry | members | public LB |
|---|---|---|---|
| 56653286 | ste16 | 2x B0 | 0.925 |
| 56771422 | ens6 | 6x B0 (3 independent pairs) | 0.925 |
| **56771454** | **mix6** | **2x B0 + 2x ConvNeXt-T + 2x EffNetV2-S** | **0.933** |

**Architecture diversity is the lever: +0.008** (4x the ~0.002 replica noise); averaging B0 replicas adds ~nothing (ens6 = the best single pair, +0.001 over the pairs' mean). Matches the offline 3-arch teacher gain (+0.012 val). Runtime should stay near the decode floor (~21 min; bigger nets add a few min of GPU at most) and +0.008 AUC ~ 9.5 min of efficiency credit, so **mix6 is the new efficiency pick and best raw score**. Next levers: more architectures/members up to the decode budget (2nd GPU unused), V2-S/ConvNeXt at higher capacity, faster decode.

### mix6 timing on the scoring box (2026-10-04, `rsna-knee-timing-mix6`, `kaggle/infer/timing_mix.py`)
Real mix6 members, T4 x2 box, 120 cold studies per config. Pure GPU per member (fp16): B0 73/69 ms/study (1.8 min/1532), ConvNeXt-T 128 ms (3.3 min), EffNetV2-S 160 ms (4.1 min); all six = **18.3 min/1532**. End-to-end (min/1532): **decode only 41.6, B0 pair 46.3, mix6 1 GPU 45.0 (repeat 44.2), mix6 on 2 GPUs 45.0** — every config equals decode-only within noise, so **mix6 costs no runtime over a B0 pair** and the 2nd GPU adds nothing. Efficiency rank 115 (10-04 board) is therefore the field moving (top-50 floor 0.932 -> 0.936), not our runtime.
**Decode time varies ~2x between boxes**: the same harness measured decode-only 21.1 min on 09-28 and 41.6 min today. The scored runtime is probably 21-45 min — worth ~0.017 AUC of efficiency score. **Decode speed is now the dominant efficiency lever**; GPU still has slack for more members (2nd T4 idle).

### Where decode time goes (2026-10-04, `rsna-knee-timing-decode`, `kaggle/infer/timing_decode.py`)
Per study: 5 series, ~150 slices, 106.5 MB, all uncompressed (explicit VR LE). Single process, seconds/study — **cold**: read 1.75, parse 0.07, pixel 0.22, v3 geometry resize 0.16 + normalise 0.24, v2 geometry resize 0.15 + normalise 0.20 (total 2.88); **warm** (same files, page cache): read 0.17, the rest unchanged (total 1.23). Throughput (min/1532, cold subsets): **Pool(4) 23.5 (repeat 23.4), Pool(8) 14.4**, 16-thread raw read 4.6 (577 MB/s).
**Inference decode is storage-LATENCY bound at our concurrency**, not bandwidth or CPU: 4 workers leave the disk idle while each waits on a cold read. The 42-min run was a slow-storage box. Fix: more concurrent reads (Pool 8+, threaded per-series prefetch) -> CPU floor (~1.05 s/study/core on 2 physical cores, ~9-11 min). Then mix6's 18.3 min single-GPU compute becomes the bottleneck -> split members over the 2 T4s (~9 min each). Expected ~14 min and much less box-to-box variance, identical predictions.

### Fast pipeline, first try (2026-10-04, `rsna-knee-timing-fast`)
New decoder (threaded reads + normalise-after-indexing) **byte-identical** to the old one (58 series, 116 volumes). Decode only: **Pool(8) 13.9, Pool(12) 13.8 min/1532** (CPU floor). But end-to-end with mix6: 1 GPU 24.7, 2 GPUs 28.4 / 27.4 (repeat), 2 GPUs Pool(12) 27.2 — the member loop is now the bottleneck (95-98% of the main loop) at ~0.97 s/study vs 0.72 s pure GPU: 8 decode workers saturate the 4 vCPUs (2 physical cores) and starve the Python thread that launches the GPU kernels; a 2nd GPU thread makes it worse (GIL/CPU contention). Next: nice the decode workers + CUDA-graph the member forwards (one launch per forward).
- `rsna-knee-timing-fast2`: CUDA-graph capture FAILS on Kaggle's torch 2.10 / T4 inside torchvision EfficientNet ("operation not permitted when stream is capturing") -> graphs default OFF.
- `rsna-knee-timing-fast3` (decode workers nice 10; min/1532): decode only 14.1; **K=1 study/pass 1 GPU 22.05**, 2 GPUs 23.0; K=4 1 GPU 24.2, 2 GPUs 24.2 (repeat 24.4); K=8 2 GPUs 23.9. Batching studies is not faster and shifts fp16 logits by up to 0.076 -> rejected; a 2nd GPU from threads does not help. nice helped (24.7 -> 22.05). mix6 is now bound by its own ~0.72 s/study of T4 compute + ~0.15 s serial CPU prep.
- **Shipped defaults** (`infer_multi.py`): NPROC 8, READ_THREADS 8, DECODE_NICE 10, RSNA_NGPU 1, STUDY_BATCH 1, GRAPHS off — same computation as before (byte-identical decode, same per-study forwards), ~22 min for mix6 on any box instead of 21-45 min (decode-bound boxes now ~14 min for lighter ensembles). Further speed must come from member compute: channels_last fp16 on T4 tensor cores (numerics shift -> needs an LB check), a process-per-GPU split, or cheaper members.

## 2026-10-05: mix6f submitted, one process per T4, Python 3.13 image
- **mix6f submitted** (56857988, `multi-submit-mix6f` v1): mix6 members unchanged on the fast decode pipeline; dry-run submission byte-identical to mix6. Expected LB 0.933, runtime ~22 min on any box (was 21-45).
- **Kaggle image moved to Python 3.13** between 10-02 (mix6: "wheels installed") and 10-05 (mix6f: "wheel install failed ... not a supported wheel" — the cp312 codec wheels). Harmless for every DICOM profiled so far (all uncompressed explicit VR LE), but the safety net was gone. Fix: `rsna-knee-wheels` now holds cp312 + cp313 builds (pylibjpeg-libjpeg 2.4.0, pylibjpeg-openjpeg 2.5.0/2.6.0, python-gdcm 3.2.6) and infer_multi.py installs only the wheels matching the interpreter, then logs which codecs import. Note: mix6f itself was scored WITHOUT the codecs.
- **Shard coordinator in infer_multi.py** (`RSNA_NSHARD`, default 2 when >= 2 GPUs): the script re-launches itself as one process per T4 (`CUDA_VISIBLE_DEVICES=i`, studies[i::2], NPROC/2 decode workers each), each running ALL members on its studies and pickling raw per-stream logits; the coordinator z-scores/blends over all studies, so the output is unchanged. Any worker failure -> single-process fallback. Separate processes avoid the GIL/CPU starvation that made a 2nd GPU from threads useless.
  - `multi-submit-mix6s` v3 dry run: **byte-identical to mix6** (max |prob diff| 0.0), wheels installed on 3.13, codecs {libjpeg, openjpeg, gdcm} importable. (v1 errored with an empty log and no failure message; the identical v2 ran fine — transient.)
  - `build_and_push_timing.py --driver`: the harness gets the whole stamped script as INFER_SRC and runs it as a subprocess on train studies (`RSNA_SPLIT=train`, `RSNA_STUDY_LIST`) — end-to-end timing of the real submission path. Appended harnesses get `RSNA_NSHARD=1`.
- **Shard timing** (`rsna-knee-timing-shard` v1/v3, `--driver timing_shard.py`, real submission script on 200-study cold train subsets, est. min for 1532 incl. ~25-30 s startup). Equivalence 1 vs 2 shards on 24 studies: max |prob diff| 0.0 (both runs).

| config | v1 box | v3 box |
|---|---|---|
| 1 process x 8 decode workers (mix6f) | 22.4 | 21.9 (blocking) |
| 2 shards x 4, spin-wait | 18.0 / 18.6 | 17.7 / 17.2 |
| 2 shards x 4, blocking-sync wait | — | 18.0 / 16.6 |
| 2 shards x 6 | 18.9 (spin) | 15.9 (blocking) |

  **2 shards = ~17-18 min vs ~22 (-4 to -5 min ~ +0.004 AUC of efficiency credit), identical predictions.** Blocking-sync vs spin: no measurable difference (my spin-wait hypothesis is not supported; kept, harmless). 2x6 vs 2x4 inconclusive (+0.9 / -1.4 min) -> keep NPROC 8. Remaining gap to the 14.1-min decode-only floor is CPU contention on 4 vCPUs.
- **channels_last fp16** (`rsna-knee-timing-cl` v4, torch 2.11 / cuDNN 9.19 on the new image), pure GPU ms/study NCHW -> channels_last: B0 68 -> 65 (x1.06, but head logits move up to 0.30, corr 0.998), ConvNeXt-T 127 -> 126 (x1.00), **EffNetV2-S 164 -> 122 (x1.35**, logits move 0.05-0.13); all six 18.4 -> 16.0 min/1532 single-GPU. With 2 shards the run is CPU-bound, so this would not shorten the end-to-end time -> **rejected** (numerics change for ~0 runtime). (v1-v3 of this kernel died with EMPTY logs; v4 ran the same harness in a subprocess and completed — the empty-log errors look like Kaggle start/infra flakiness, not the code.)
- **mix6s submitted** (56858840, `multi-submit-mix6s` v3): expected 0.933 at ~17-18 min. If it scores 0.933 it replaces mix6 as the efficiency pick.
- **mix6f (56857988) and mix6s (56858840) scored ERROR.** Two candidate causes, separated by `rsna-knee-timing-full` (real script, ~1500 cold train studies per config, box memory sampled every 15 s):

| config | studies | wall | peak box memory |
|---|---|---|---|
| A: 2 shards, BOUNDED decode-ahead (MAXQ = 2 x NPROC) | 1532 | **15.5 min** | **9.8 GB, flat** |
| C: 1 process x 8, unbounded (= mix6f) | 1450 | 21.5 min | **23.1 GB** (main RSS 18.6 GB, grew linearly until decode finished) |
| B: 2 shards, unbounded (= mix6s v3) | 1425 | 14.5 min | 10.4 GB |

  (1) The unbounded `imap_unordered` backlog is real in mix6f's config (decode outruns the members -> decoded studies pile up, ~19 GB), so it may have contributed to mix6f's failure; it is harmless with 2 shards. Fixed anyway: a semaphore-gated task generator keeps at most MAXQ studies in flight (`RSNA_MAXQ`, 0 = old behaviour).
  (2) **Our own GPU kernels killed the scoring runs**: a submission's scoring rerun occupies one of our 2 GPU sessions, and every empty-log ERROR today coincides with a scoring run + 2 of my kernels (mix6f submitted 17:23, then mix6s v1 + timing-shard v1 pushed; mix6s submitted 18:09, then timing-full + mix6b pushed). mix6s's config does not have the memory problem, so (2) is its cause. Rule: while a submission is PENDING, run at most ONE other GPU kernel.
- **mix6b submitted** (56860040, `multi-submit-mix6b` v3, run with NO other GPU kernels): mix6 members, 2 shards, bounded queue, cp313 wheels; dry run byte-identical to mix6; full-scale 15.5 min for 1532 studies (vs ~22 for mix6f's pipeline and 21-45 for the original mix6).
- **ROOT CAUSE of the 3 ERRORs: the Docker image.** All three errored submissions report `error_description: "A system error. Please try resubmitting..."` (via the API's submission objects), and all three kernels were committed on the NEW image `gcr.io/kaggle-private-byod/python@sha256:2757e0c7...` (Python 3.13, torch 2.11), while every scored submission (ens6, mix6) was on `...@sha256:37c64f7d...` (Python 3.12, torch 2.10). mix6b v3 errored ~3 min after submission even with no other GPU kernels running. Fix: `build_and_push_multi.py` now pins `docker_image` = the 3.12 image (`docker_image_pinning_type: original`; `--image=latest` drops the pin). mix6b v4 on the pinned image: dry run Python 3.12.13, codecs installed, byte-identical to mix6 -> submitted as 56860118.
  (The session-conflict and memory explanations above were secondary at most; the bounded queue stays as cheap insurance.)
- **mix6b v4 = 0.933** (56860118; submitted 19:14:24, COMPLETE by 19:29:51 UTC -> the scoring run took <= 15.5 min end to end, matching the full-scale test). Same score as mix6 at ~15 min instead of 21-45 -> **new efficiency pick**.

## mix8 = mix6 + ResNet-50 pair (4th architecture family, 2026-10-05)
- Students `r50s16_v2` / `r50s16_v3` trained on the desktop (`.work/runs/queue_d4.sh`, user OK to run next to the idle vLLM servers): ResNet-50, ste16 recipe (16 ep, --final, hybrid labels, teacher r2v alpha .5, v2+v2alt / v3+v3alt), 3.1-3.5 min/epoch, ~59 min each; final loss 0.4693 / 0.4698 (V2-S 0.4626). Exported + WNN heads + packaged as datasets `rsna-knee-r50s16-v{2,3}`.
- `multi-submit-mix8` v1 dry run (py3.12 pinned image, 2 shards): both R50 members load (`resnet50ft`), max RSS 2.0 GB/shard; vs mix6 max |prob diff| 0.107, corr 0.991. Not yet submitted (awaiting user go-ahead).
- **mix8 = 0.934** (56862931, submitted 22:39:10, COMPLETE by 23:05:37 UTC — that wall includes a slow Kaggle GPU queue that evening, the dry run had sat QUEUED 30+ min, so it is not a runtime measurement). +0.001 over mix6/mix6b = inside the ~0.002 replica noise; 4th family expected to help slightly on private. Efficiency call depends on the real runtime (+0.001 AUC ~ 1.2 min): same-box timing `rsna-knee-timing-cmp` (mix8 / mix6 / mix8, 1532 cold studies, pinned py3.12 image) running.
- **Same-box runtime** (`rsna-knee-timing-cmp`, pinned py3.12 scoring image, real 2-shard path, cold train studies): **mix8 16.86 / 16.92 min per 1532, mix6 15.76** -> the ResNet-50 pair costs **+1.1 min** (~0.0009 AUC of efficiency credit) for +0.001 public = a tie on the public numbers. Pick **mix8** for efficiency AND raw score: equal on public, and a 4th architecture family is the change most likely to hold up on the private 70% (diversity was the one robust lever: +0.008 for the 3rd family).

## Full-corpus Opus relabel (2026-10-06)
The remaining **3407 reports** (all except September's 1000) labelled by Opus 5.5 subagents with the same blind `CRITERIA.md` prompt: 69 batches of 50, opaque shuffled ids (`.work/relabel/full/`: batch/out files, `index.json`, `check_full.py` validator — all 69 valid), up to 20 concurrent, ~2.5 min per batch, ~6.7M subagent tokens total (~1,950/report).
- **Calibration first** (`.work/relabel/cal/`, the 58 gold reports, 157k tokens): gold-58 macro AUC on the 8 labels the hybrid takes from Opus — weak 0.899, September Opus 0.934, **Opus 5.5 0.926** (12-label macro 0.889 / 0.900 / 0.898): same quality within gold-58 noise.
- **Plan usage (Max):** weekly 23% -> 29% (**~6% for the whole relabel**); 5-hour window 10% -> 54%.
- Opus 5.5 vs September Opus on their own rows: prevalence (p > 0.5) slightly lower (e.g. Medial OA 0.136 vs 0.189, Fracture 0.042 vs 0.070) — same conservative bias the quantile map removes; Spearman vs the weak table matches September's (Medial Meniscus 0.936 / 0.936, PF OA 0.915 / 0.898, Fracture 0.419 / 0.520).
- `data/labels/weak_labels_hybrid_full.csv` (`.work/relabel/build_full_hybrid.py`): September's 1000 hybrid rows unchanged + the 3407 new rows with the same recipe (8 win labels = Opus rank quantile mapped onto the weak table's marginal over those rows; Lateral Meniscus, Effusion, Synovitis, Baker's stay weak). Supervised cells at mask band 0.1: 0.971 weak, 0.972 hybrid, 0.978 hybrid_full. Raw Opus 5.5 table: `.work/relabel/opus55_3407_raw.csv`.
- Caveat: gold-58 cannot score this (all gold studies were in September's 1000, whose rows are unchanged); the September 1000-row hybrid moved gold +0.027 but LB +0.000. The test is retraining students on the full table and comparing on the LB.
- Data notes from the labellers: a few reports are truncated at the findings header (e.g. Dutch "Bevindingen:" with nothing after), one is a shoulder MRI (Bulgarian), a few contradict themselves; these got near-prior values.

## Training moves onto the LocalCluster Slurm, preemptible (2026-10-06)
The desktop/Spark GPUs belong to the user's LocalCluster (k3s + Slurm via Slinky, ~/Projects/LocalCluster). New Slurm QOS
`background` (priority 0, GraceTime 2 min, preempted/requeued by QOS `normal`, e.g. `scripts/desktop-claim`); account `people`
may use it. LocalCluster AI's dashboard got Pause/Resume/Cancel on your jobs and a "+" submit form (job-gateway:7, ai-hub:8).
- `scripts/train_local.py`: checkpoint/resume (`<out>/ckpt.pt` every epoch and on SIGTERM/SIGUSR1 at the next optimizer step;
  seeded per-epoch order so a resumed epoch skips exactly the batches done; exits 3 after a signal checkpoint; skips a run
  whose preds.npz exists). `scripts/head_local.py`: `HEAD_WEAK` env picks the head's label table.
- `cluster/`: `sync.sh` (code + labels to /var/lib/localcluster/models/rsna = jobs' /models/rsna on pro6000-0; caches as hard
  links), `job.sbatch` (teacher | student = train -> features -> WNN head), `assemble_teacher.sh`, `lc_submit.sh` (sbatch as
  nathan via the login pod; wrapper on stdin because /models isn't in the login pod), `pyproject.toml` + `uv.lock` (jobs run
  `uv sync --frozen`: they run as cluster uid 20001 and can't write the code dir), `submit_relabel.sh`.
- **Gotcha found:** on `scontrol requeue`/preemption Slurm sends SIGTERM to the batch SHELL only (proctrack/cgroup, KillWait
  30 s, then SIGKILL) — the python child never saw it. job.sbatch now runs the trainer in the background, forwards TERM/USR1,
  and keeps waiting until it exits. Verified on job 99: requeuehold -> "checkpointed epoch 1 batch 238" in 1 s; release ->
  "RESUMED ... 238 batches already done" (Slurm adds a ~2.5 min BeginTime before a requeued job may restart); epoch 1 then
  finished normally (loss 0.6059). Throughput in Slurm = direct runs (~0.35 s/step B0); GPU memory capped to shards x 8 GB.
- **Queued (jobs 99, 105-127):** teacher tn1 (B0/V2-S/ConvNeXt x 5 folds, 8 ep, hybrid_full labels, no distillation) ->
  tn1_assemble (oof_tn1.npz) -> 8 students sn_{b0,cnxt,v2s,r50}_v{2,3} (mix8 recipe on hybrid_full + teacher tn1, heads on
  hybrid_full). ~14 h sequential on pro6000. Host watcher `.work/runs/chain_mix8n.sh` packages each student as
  rsna-knee-sn<arch>-v<g> and pushes the mix8n dry run; submission stays manual.
- **2026-10-06 evening:** the user's other sessions (LLMExperiments `cands-*`/`probe-*`, `embeddinggemma-*`) started submitting
  normal-QOS jobs to pro6000, which preempted the RSNA queue repeatedly (15:28-22:14 UTC); every preemption checkpointed and
  resumed as designed (e.g. tn1_b0_f2 "RESUMED ... 405 batches already done" -> DONE). By 23:10 UTC 7/15 teacher folds were done.
  Each RSNA job asked for all 12 Slurm CPUs of the desktop, so even a 2-CPU job preempted it: pending jobs were cut to
  `-c 8 --mem=40G` (scontrol update NumCPUs/MinCPUsNode/CPUsPerTask/MinMemoryNode) so small jobs fit alongside.
- **2026-10-07: teacher tn1 done** (15 folds + oof_tn1.npz). All 8 students TRAINED fine, but 7 were OOM-killed (Slurm
  `--mem=40G`) in `scripts/extract_local.py`: `ThreadPoolExecutor.map` submits all 4407 studies at once and holds every
  decompressed volume until the GPU takes it (~69 GB) — harmless on the 121 GB host, fatal under a job memory limit (the same
  unbounded-map bug as infer_multi's decoder). Fixed with a 32-study bounded read-ahead; the post-training steps (features + WNN
  head) re-run via `cluster/resubmit_post.sh` as small jobs (2 shards, 4 CPUs) next to the last student's training. Measured:
  extraction 124 s for B0; the WNN head step peaks at **16.2 GB RAM** for B0 (C=1280) -> post jobs get 24 GB, R50 32 GB.
- **mix8n** (`multi-submit-mix8n` v1, datasets rsna-knee-sn{b0,cnxt,v2s,r50}-v{2,3}): the mix8 recipe retrained end to end on
  the full relabel (teacher tn1 on hybrid_full; students on hybrid_full + oof_tn1; WNN heads on hybrid_full). Dry run clean
  (py3.12 image, 8 members, 2 shards); vs mix8 corr 0.904, max |prob diff| 0.33 (mix8 vs mix6 was 0.991) -> the labels
  changed the models substantially. tn1 fold-mean on gold-58 per arch: B0 0.893, V2-S 0.889, ConvNeXt 0.897.
  Submitted 2026-10-07 12:41 UTC as 56911023 (user OK).
- **mix8n = 0.928** (56911023) vs mix8 0.934: **the full Opus relabel LOSES 0.006 on the public LB** (beyond the ~0.002 replica
  noise; same architectures/recipe otherwise). With September's 1000-report relabel at +0.000, the Opus label table does not
  match the hidden test grading better than the public weak blend — at full coverage it matches worse. Caveats: the teacher
  changed too (tn1 = round-1 style on the new labels vs mix8's round-2 teacher r2v), and the 8 "win" labels were chosen on
  gold-58 (likely overfit; Opus 5.5 is below weak on gold for Medial OA). Labels are a dead lever; picks stay mix6b (efficiency)
  and mix8 (raw).

## Public 0.95 notebooks -> CoAtNet-2 + per-finding attention student (2026-10-08 .. 10-10)
- **The 0.95 public notebooks** (`.work/pubnb/`) are stacks around `nartaa/rsna-knee-publication-swa-weights-20261007`: two single
  CoAtNet-2 checkpoints, 384 px 0.949 (~26 min) and 224 px 0.945 (~7.2 min submit->scored). Checkpoint names contain `blendjev_oai`
  and the notebooks carry the OAI acknowledgement -> trained partly on OAI (signed DUC), the same kind of restricted-access data the
  host ruled out for KneeCoT (forum 734109, 2026-08-25). Not used, not even as a teacher (rule risk + they saw all train studies).
- "Copy their reader" (decode only the slices the model uses) is worth ~nothing for us: our members already read ~93% of every
  series' slices. Their speed is the model/sampling, not the file reader.
- **Architecture ideas taken instead (no OAI data):** `train_local.py --arch coatnet2` (timm `coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`,
  built at 256 px) and `--head attn` (AttnHead: per-finding softmax attention over all 5 x 16 windows, the Raptor head);
  extract_local.py / infer_multi.py support both (attention head's numpy inference matches torch within 2e-7).
- 2026-10-10 (overnight, autonomous, desktop GPU free): Slurm job 166 had FAILED in 8 s — `cluster/sync.sh` copied the HF cache
  with `cp -r`, which kept `model.safetensors` as a symlink into `~/.cache/.../blobs/fb/...` (dangling under /models). Fixed
  (`cp -rnL`). Bench: batch 4 OOMs at 80 GB; new `--grad_ckpt` (timm set_grad_checkpointing) -> peak 35 GB, **3.5 studies/s =
  20.5 min/epoch** (channels_last makes no difference in training).
- **Inference cost** (`scripts/bench_infer.py`, PRO 6000, fp16, one study = 80 windows, channels_last / plain): B0 6.8/7.2 ms,
  ConvNeXt-T 9.4/9.6, V2-S 14.3/15.2, R50 9.4/14.1, **CoAtNet-2 39.3/50.9 ms**. mix8 = 80-92 ms per study for all 8 members; the
  R50 pair (19-28 ms) measured +1.1 min on Kaggle -> one CoAtNet member is roughly **+2-2.5 min (~0.002 AUC of efficiency credit)**,
  a pair ~+4-5 min. So a CoAtNet member must add >~0.002 public to pay for itself on efficiency (it would still help raw score).
- Provenance check of the older public "Raptor" CoAtNet weights (dreaddevelopment/raptor-knee-maxspan, -native384): descriptions
  mention no external data; single model 0.926-0.928 public at 384 px, 62 windows -> far too slow for us and trained on all train
  studies (in-sample teacher). goodpjw2008/rsna-knee-2-5d-convnext-reader: ConvNeXt-T MIL, report soft labels, 3 folds 0.929 alone.
  Neither is a better teacher than r2v; not pursued.
- **Run `cs12_v3`** (Slurm job 200, started 05:28 UTC): CoAtNet-2 + attn head, mix8 student recipe (r2v teacher alpha .5, hybrid
  labels, cache v3 + v3alt alt_p .5) but **12 epochs, backbone lr 1e-4** (CNN members use 3e-4; the public CoAtNet recipe uses 8e-6
  backbone / 1e-3 head / wd .02 / 10 ep, so 3e-4 looked risky for an attention net) and **--holdgold** (gold-58 per epoch as a
  sanity check against a broken run; 58 fewer training studies than --final is negligible). ~4.3 h + export.
- **cs12_v3 result** (clean held-out gold-58 per epoch): 0.791, 0.848, 0.882, 0.886, 0.887, 0.886, 0.906, **0.912** (ep 8), 0.912,
  0.911, 0.910, **0.911** (ep 12, final). Previous distilled students on fold 0 / holdgold reached 0.894-0.898 gold, r2v teacher
  members ~0.90 -> best single model we have on gold (+~0.013; at gold-58 noise, so only the LB decides). Loss 0.4766 final.
  Export: features 272 s, WNN head trained on mean/max pooled features (C=1024). Packaged as ohioboy/rsna-knee-cs12-v3 (279 MB).
- Pushed (chain `.work/runs/chain_mix9.sh`): `multi-submit-mix9` dry run = mix8 + cs12_v3 at 1.5/0.5 (one family's share), and
  `rsna-knee-timing-cmp9` (timing_cmp9.py = timing_cmp.py with DROP=cs12: mix9 / mix8 / mix9 on 1532 cold train studies each).
- Queued Slurm job 201 `cs12_v2` (same recipe on cache v2 + v2alt), runs after 200, ~4.5 h.
- **mix9 = 0.934** (57039058, submitted 10:05:55 UTC, COMPLETE by ~10:30) = tie with mix8 (0.934). One CoAtNet member (gold-58
  0.911, our best single model on gold) adds nothing visible on the public LB, at roughly +2 min runtime -> **not an efficiency
  improvement; picks unchanged (mix8 / mix6b)**. Gold-58 misled again (cf. 09-23 and the relabel).
- Diagnostic: `multi-submit-cs1` = cs12_v3 ALONE (dual head .75/.25, still a hybrid) to learn whether CoAtNet is strong but
  redundant with the 8-member mix, or simply not stronger. Reference single-family entries: ste16 (2x B0) 0.925.
- **cs1 = 0.929** (57039650, cs12_v3 alone, one member, dual head) vs 0.923-0.925 for every earlier 2-member single-family entry
  (ste16 2x B0 0.925, str2v16 0.924): **CoAtNet-2 + attention head is our strongest family (+0.004-0.006 single)** — the gold-58
  lead was real, but the 8-member mix is saturated at 0.934 so one member doesn't move it.
- Next: cs12_v2 (job 201, running) -> mix10 = mix8 + CoAtNet pair (v2+v3, 0.75/0.25 each = one family's share). Also worth
  testing later: a smaller mix built around CoAtNet (e.g. 2x CoAtNet + 2x ConvNeXt + 2x V2-S).
- **Same-box timing (rsna-knee-timing-cmp9, T4 x2, pinned py3.12, 1532 cold studies): mix9 25.65 / 25.61 min vs mix8 17.16 min
  -> ONE CoAtNet-2 member costs +8.5 min** (~0.007 AUC of efficiency credit). My desktop extrapolation (+2-2.5 min) was 4x too
  low: on the T4 the CoAtNet member is GPU-bound (fp16 attention, no channels_last), not hidden behind decode. **CoAtNet-2 is
  dead for the efficiency track** (mix9 loses ~0.007 eff-AUC; mix10 with a pair would be ~34 min). Possible use: raw-score slot.
  mix10 dry run may still be pushed by chain_mix10.sh when cs12_v2 finishes, but it will NOT be submitted for efficiency.
- cs12_v2 paused at epoch 4 (`scontrol requeuehold 201`, checkpointed; `scontrol release 201` resumes) to free the GPU for a
  runtime-free test of the other half of the idea: **the per-finding attention head on a cheap backbone**. `cnxa16_v3` (job 202)
  = cnx16_v3's exact recipe (ConvNeXt-T, 16 ep, --final, lr 3e-4, r2v alpha .5, v3+v3alt) with `--head attn`. LB pair:
  cnx1 (cnx16_v3 alone, linear head, submitted) vs cnxa1 (cnxa16_v3 alone).
- **OAI rule status (forum, read 2026-10-10 ~12:00 UTC):** host (Po-Hao Chen) in 741819 (~09-21): OAI "does not violate the
  rules if it is generally accessible to all participants without an escalated (i.e. institutional) review and sign-off or
  access to a legal team, and is free of charge"; no comment on OAI's own terms. Since then participants report NDA approval as
  an individual with "Institutional Approval Required: No" and an NDA reply on intended accessibility (743416), but also that NIH
  blocks access from some countries (e.g. China). Direct questions on the OAI-trained public 0.949 weights (747455, 747660, and a
  10-08 request in 743416 for a yes/no before Oct 22) have NO host answer yet. -> The earlier "KneeCoT ruling covers OAI" reading
  was too strong: under the 09-21 criterion OAI probably passes; risk now = an unanswered host ruling + country access issue.
- **cnx1 = 0.930** (57040582, cnx16_v3 alone: ConvNeXt-T, linear head) >= cs1 0.929 -> CORRECTION: CoAtNet is NOT our strongest
  family; a single 16-ep distilled member of either kind scores ~0.93. (Two-member entries earlier: 0.923-0.925, B0.)

## Replicating the public clean CoAtNet recipe (no OAI) — started 2026-10-10 midday (user: "use their recipe, without oai")
- Source: nartaa (Danial Zakaria) write-up, forum 746792: score history with competition data only = 0.939 (80 slices / 78
  windows) -> 0.940 (96 slices, 384 cache, 94 windows) -> **0.942 (+ blend/JEV labels)**; their fast 224 px model 0.940 without
  OAI; OAI (+2,399 knees) gave +0.005 -> 0.945 / 0.949. Fewer windows hurt: 94 -> 24 windows 0.940 -> 0.934. Their 224 entry
  turns around in ~7.2 min incl. CoAtNet -> their whole pipeline is ~2x faster than ours (my 10-08 "the reader is worth nothing"
  call was wrong: the end-to-end time says otherwise).
- Public assets `nartaa/rsna-knee-hpo-assets` (CC0, Sep 25, pre-OAI) in `.work/nartaa_assets/`: `train_knee.py` (the training
  script), label tables (labels_v1_blend etc., 4349 rows, gold excluded), folds. Recipe: timm CoAtNet + per-finding attention MIL
  (= our AttnHead), **k=12 random 3-slice windows per study in training**, k_eval evenly spaced, input [0,1] (no ImageNet norm),
  no flips, +-10% brightness jitter, BCE with pos_weight clip((1-prev)/prev,1,10) on soft labels, OneCycle(pct .15), clip 3.0,
  average of the top-3 epochs' weights; 0.940 run: bb lr 4.01e-5, head 1.95e-3, wd .0588, 16 ep, bs 1 x accum 16.
- Their labels vs ours (4349 studies, Spearman blend vs weak_avg / hybrid): .87-.98 for 11 labels, **Fracture 0.18 / 0.24**;
  their positives rarer (Effusion p>.5 0.45 vs 0.60). Labels are not the main difference.
- Code: `scripts/train_raptor.py` (their recipe on our zstd caches; bag of 3-slice windows within slots, k=12 train / 94 eval,
  central 0.8 crop -> 224, ImageNet norm, pos_weight BCE, last-3-epoch weight average, epoch-level resume under Slurm),
  `scripts/extract_raptor.py` (window-bag features [n,1,K,C] -> WNN head via head_local.py: meanmax over the bag), infer_multi.py
  raptor members (`geometry.json` mode=raptor; `raptor_windows()` checked identical to training's eval bag on cache3z studies),
  `cluster/job.sbatch` mode `raptor` (train -> extract_raptor -> head_local).
- Their inference (subagent read of the 0.945 notebook): ImageNet norm + central 0.8 crop of a 140 mm/384 px cache -> 224; windows
  may straddle slot boundaries (ours don't); one fp16-autocast CoAtNet forward over all 94 windows per study, one model copy per
  T4 in one process, 4 decode processes. Their reader parses only the first 4 KB header of each file, decodes ONLY the ~96 picked
  slices (np.frombuffer), and computes percentiles from raw-value histograms -> decode hides under GPU time (~7 min total). Ours
  decodes every slice of every series with pydicom + float percentiles -> CPU-bound ~16 min with GPU time stacked on top. The
  CoAtNet itself is not slow (~0.5-0.6 s/study/T4 at 224x94); our +8.5 min was GPU time that could not hide behind decode.
- Run rc1 (job queued after the bench): coatnet2@224, k 12/94, crop .8, imagenet, bb 4.01e-5 / head 1.95e-3 / wd .0588, 16 ep,
  bs 8 x accum 2, hybrid labels, no teacher, no alt aug, --holdgold on cache3z. Compare gold-58 with cs12_v3 (0.911).
- **cnxa1 = 0.928** (57042333, ConvNeXt-T + attention head alone) vs cnx1 0.930 (same recipe, linear head): the per-finding
  attention head does NOT help a CNN member in our recipe (-0.002 = noise). If their recipe wins, it is not the head alone.
- rc1 bench: 31 studies/s at k=12 -> **2.3-2.4 min/epoch** (cs12_v3: 20.5) and 8.4 GB. Gold-58 by epoch: .747 .801 - .855 .860 .890 .900 ...
- Queued rc2 (after rc1) = rc1 with THEIR label table (nartaa labels_v1_blend) instead of our hybrid labels: one-variable test.
- **rc1 = 0.932** (57043640): ONE CoAtNet-2@224 trained with the public clean recipe (40 min on the desktop, no teacher, no alt
  aug, our hybrid labels, gold-58 0.906) -> **best single model we have** (cs1 0.929 after 4.3 h, cnx1 0.930, 8-member mix8
  0.934). Their reported no-OAI 224 model is 0.940 (96-slice 140 mm cache, their labels + JEV), so ~0.008 is still on the table.
- rc2 (their labels) gold-58 by epoch 10-13: .911 .917 .914 .912 vs rc1 .908 .907 .909 .906 (noise-level, but leaning up). LB tomorrow.
- Next (ranked): (1) rc2 on the LB; (2) cheap variants at ~40 min each (alt-series aug, r2v distillation, 96-slice-equivalent
  density, k_eval); (3) small ensembles rc + cnx/v2s; (4) the fast reader (decode only picked slices) — needed before any of
  this wins on efficiency, since a CoAtNet member's GPU time only hides if decode stops being the bottleneck.
- Queued rc3 = rc1 + r2v teacher alpha .5; rc4 = rc1 + alt-series aug (cache3altz, alt_p .5). Chains package + dry-run rc2/rc3/rc4 automatically (chain_single.sh); submissions manual (0 slots left 10-10).

## Fast reader for single-geometry entries (2026-10-10 afternoon, user OK'd "start")
- Break-even vs the 0.949 @ ~26 min OAI entries (0.01 AUC = 11.9 min): AUC ~0.941 at 17 min, ~0.937 at 12, **~0.933 at 7-8 min**.
  rc1 (0.932) only competes if the pipeline gets near their ~7 min.
- Our decode is exact-by-design (percentile over ALL slices of a series), so "decode only the picked slices" cannot be exact for
  us and would save little (most series <= 48 slices). Oct-4 profile per study (s, single process): read 1.75 cold (latency; solved
  by concurrency), parse .07, pixel .22, v3 resize .16 + normalise .24, v2 resize .15 + normalise .20. An rc-only entry needs ONLY
  the v3 geometry -> ~0.35 s/study less CPU than mix8 with no code change.
- `rsna-knee-timing-one-rc1` (`timing_one.py`, --driver): rc1 alone, real 2-shard path, 2 x 1532 cold train studies, OLD reader.
- **RSNA_FASTREAD** (infer_multi.py `fast_slice`, default on): DICOM header walker (after the public 0.945 reader) + np.frombuffer
  pixels with pydicom>=3 unused-bit correction, returning exactly read_series' (pos, instance, float32 pixels after slope/intercept,
  PixelSpacing); anything unusual falls back to pydicom on the same bytes. Check: `rsna-knee-timing-fastread`
  (`timing_fastread.py`): old vs new read_series on ~1500 series of 300 random train studies, both geometries, must be
  byte-identical; fast-path hit count; warm timing both orders.
- rc2/rc3/rc4 gold-58 (last-3 avg): 0.916 / 0.911 / 0.911 (rc1 0.906); all three dry runs clean, to submit after the 00:00 UTC reset. Queued rc5 = rc2 labels + r2v teacher .5 + alt aug .5 (all three changes).
- **FASTREAD exactness: 0 mismatches** over 1,382 series (300 train studies, both geometries), 47,653 slices ALL on the fast path
  (pydicom 3.0.2, numpy 2.0.2 on the pinned image). Warm decode (both geometries): 1.14 -> 1.01 s/study (-12%; first pass 1.66 cold).
- **rc1 alone, OLD reader: 13.12 / 13.11 min per 1532** (mix8 17.2). Efficiency vs mix8: +4.1 min ~ +0.0034, -0.002 AUC -> rc1
  alone is already ~+0.0014 better than mix8 on the efficiency formula (small). Re-timing with FASTREAD: `rsna-knee-timing-one-rc1f`.
- rc1 alone with FASTREAD: **12.23 / 12.29 min** (old reader 13.1) -> -0.9 min, identical output. Instrumented run (time in member forwards vs wall per shard): rsna-knee-timing-one-rc1i.
- **rc1 instrumented (FASTREAD): per shard 405-451 s inside member forwards of ~680-730 s wall** -> ~280 s/shard waiting on decode:
  still decode-bound; if decode hid fully behind the CoAtNet the entry would be ~7.5 min.
- Added (infer_multi.py): `RSNA_FASTPCT` (default on) = exact np.percentile via one in-place partition + numpy's own lerp (startup
  self-test vs np.percentile incl. dtype; local numpy 2.5.x passes; only ~12 -> ~10 ms per series, so normalisation is NOT the big
  cost the old profile suggested — that profile predates normalise-after-indexing), `RSNA_RAPTOR_CL` (default on) = channels_last
  + cudnn.benchmark for raptor members (desktop: CoAtNet x1.3). Kernel `rsna-knee-timing-cfg-rc1` (timing_cfg.py): 120-study
  equivalence (FASTPCT 0 vs 1 must be identical; CL prob shift), then cold 766-study timings CL0 / CL1 / CL1 NPROC12 / CL1 repeat.
- **timing-cfg-rc1:** FASTPCT 0 vs 1 -> submission **identical**; RAPTOR_CL prob shift max 0.0010 (mean 0.00015). Cold 766-study
  runs (min per 1532): CL0 13.11, **CL1 12.70 / 12.75**, CL1 + NPROC 12 12.37. Per shard still only ~200 of ~360 s in members ->
  decode-bound, and NOT by CPU: ~3.8 s wall per study per decode worker vs ~0.7 s CPU -> **storage latency** (5 series read one
  after another, each a listdir wave + a read wave).
- Added `RSNA_STUDY_READ` (default on, `RSNA_STUDY_THREADS` 32): list all candidate series concurrently, read every first-choice
  series' files in ONE study-wide pool, decode from those bytes (fallback path unchanged). Test kernel `rsna-knee-timing-cfg2-rc1`.
- **timing-cfg2-rc1: study-wide read = NO gain** (cold 766, min/1532: off 12.27, on 12.44, on+64 threads 12.85, on+NPROC 12 12.51)
  -> reverted (removed). Its 120-study equivalence was not bit-identical (max 0.0009) because RAPTOR_CL's cudnn.benchmark picks
  kernels per run (the CL-off FASTPCT test WAS identical) -> with CL on, rc predictions jitter ~1e-3 run to run (harmless).
  So the floor is CPU, not latency: ~0.75 s/study of v3 decode on 4 vCPUs + the GPU-feeding threads. Current rc1: ~12.3-12.7 min.
- **Decode CPU profile** (`rsna-knee-timing-prof-rc1`, warm, 1 thread, v3 only, 80 studies, 147 slices x 303 kpx per study):
  read bytes 316 ms (40%), normalise 159 (20%), fast_slice incl. float conversion 119 (15%), crop+resize 117 (15%), percentile 70
  (9%), stack 19 -> **800 ms/study**; real study_volumes (8 read threads) 620 ms/study warm.
- Added `RSNA_FASTNORM` (default on): the normalise expression's ops in place in the dtype numpy picks (float64 under NEP 50) ->
  identical values (local check, 20 random volumes), ~25% faster. Kernel `rsna-knee-timing-cfg3-rc1`: FASTNORM equivalence
  (CL off) + cold 766 timings with /proc/stat CPU utilisation sampling (is the box CPU-saturated?) + DECODE_NICE 0.
- Queued rx1 = their recipe on ConvNeXt-T (bb lr 1e-4) with cnx16_v3's labels/teacher/alt -> recipe effect on a cheap CNN (vs cnx1 0.930).
- **timing-cfg3-rc1:** FASTNORM **identical**; **box is CPU-saturated** (/proc/stat 93-97% of all 4 vCPUs busy during cold runs).
  min/1532: FASTNORM off 11.81, on 11.95 (same within box noise), **DECODE_NICE 0: 11.23**. -> DECODE_NICE now defaults to 0 when
  every member is a raptor member (10 otherwise, as mixes were GPU-feed-bound). Added RSNA_MMAP (mmap instead of read(), same
  bytes; pydicom fallback gets bytes()). Kernel `rsna-knee-timing-cfg4-rc1`: MMAP equivalence + timings default/mmap/mmap NPROC12/repeat.
- Break-even vs 0.949 @ ~26 min: ~0.938 at 12.5 min, 0.936 at 10, 0.935 at 9, 0.933 at 7.5.
- **timing-cfg4-rc1:** MMAP identical but SLOWER cold (13.66; 10.83 with NPROC 12) -> stays off. **Current defaults (FASTREAD +
  FASTPCT + FASTNORM + RAPTOR_CL + nice 0 for raptor entries): rc1 = 9.94 / 10.27 min per 1532** (13.1 this afternoon). Shards now
  spend ~220-250 of ~280 s in member forwards -> close to GPU-bound; next minutes must come from the model side (fewer windows,
  a cheaper backbone such as rx1, TensorRT-like tricks) or from cheaper-by-design preprocessing (needs a new cache).
- Rebuilding rc2-rc5 + rx1 submit kernels on the current infer_multi.py (their dry runs were built with the old reader) so the
  scored runtimes reflect the speedups; submissions after the 00:00 UTC reset.
- **rx1 (ConvNeXt-T @224, raptor recipe) alone: 9.11 / 9.15 min per 1532**, members only ~180 of ~520 s per shard -> the exact
  decode pipeline's CPU floor is **~9 min**; the CoAtNet costs only ~+1 min on top (rc1 ~10). Below ~9 min needs cheaper-by-design
  preprocessing (their reader: picked slices only, percentile from raw-code histograms, uint8 LUT before resize) = new cache +
  retrain. Worth ~+0.002 AUC-equivalent for 10 -> ~7.5 min.
- Rebuilt submit kernels rc5/rc2/rc3/rc4/rx1 on the current reader: all dry runs COMPLETE (17:30-17:40 EDT).

## v5 cache = the public reader, for both training and inference (2026-10-10 evening, user OK'd)
- `kaggle/infer/fastread_pub.py` = the public 0.945 notebook's reader module VERBATIM (nartaa; credits dreaddevelopment's Raptor),
  decoded from its base64 blob. `make_builder("study_lut", IMG, SLOTS)`: one header pool over all files of the 5 chosen series
  (4 KB pread each, fds kept), pixels read+decoded only for the picks, 2-98% span by position, picks 26/22/18/12/18 (Sag FS, Sag
  non-FS, Cor FS, Cor non-FS, Ax any) = 96 slices, 2/98 percentile from raw-code counts, one LUT per series, 140 mm crop, INTER_AREA
  to IMG, uint8 [96, IMG, IMG] + mask.
- `kaggle/preprocess/preprocess_v5.py` (+ `build_and_push.py N --v5 --img 288`): cache kernels `rsna-knee-cache5-288-shard-{0..4}`,
  output [n, 1, 96, 288, 288] (one 96-slice slot; train_raptor's single-slot window rule ~= their stacked rule). 288 px so the
  0.8 central crop is ~230 -> 224 (they store 384 -> 307 -> 224; 288 keeps the cache ~35 GB raw).
- **Probe (200 studies, CPU kernel, 4 procs, cold): 0.231 s/study wall = ~5.9 min per 1532 decode-only** (our exact pipeline's
  decode floor ~9 min); mean 91.9/96 valid slices, 0 errors.
- train_raptor/extract_raptor: single-slot caches (`slot_order`, geometry `cache: v5`); infer_multi: v5 members decode with the
  same builder (source stamped into the script as FASTREAD_SRC by build_and_push_multi/timing), geometry key (IMG, -1, 96, 140).

## 2026-10-11 LB: their labels are the lever
- Submitted 00:01 UTC (fast-reader v2 kernels): **rc2 0.938** (57055276, their labels), **rc5 0.938** (57055241, + teacher + alt),
  rc3 0.933 (teacher), rc4 0.933 (alt), rx1 0.923 (ConvNeXt-T, recipe). vs rc1 0.932: **labels +0.006**, teacher/alt +0.001 = noise.
  A single CoAtNet now beats mix8 (0.934) at ~10 min vs ~17. Public LB shows ohioboy 0.938, rank 2779/5785 (the 0.94-0.95 crowd).
  Efficiency vs 0.949 @ ~26 min: break-even at 10 min is ~0.936 -> rc2 should already be ahead (pending the efficiency snapshot).
- v5 cache fetched (4407 studies, 1.37x zstd, .work/cache5-288z). **Run rv2** = rc2 config on v5 (their labels, no teacher, holdgold).
- (Note: the session sat idle 00:20-22:15 UTC on 10-11 — no work was lost, but no progress was made either.)
- **rv2 = 0.940** (57088329, submitted 00:01:18, COMPLETE by 00:09:25 UTC) = rc2's recipe on the v5 cache (public reader for training
  AND inference), gold-58 0.9165 (rc2 0.9162). **Same-box runtime 7.90 / 7.64 min per 1532** (timing-one-rv2), shards spend
  427-435 of ~437 s in member forwards -> fully GPU-bound, decode hidden. Matches the authors' clean (no-OAI) 0.940.
  -> **NEW EFFICIENCY PICK: rv2 57088329 (0.940 @ ~7.8 min)** (replaces mix8 0.934 @ 17 / mix6b 0.933 @ 15.8). vs 0.949 @ ~26 min:
  break-even at 7.8 min ~0.934 -> ahead by ~0.006 AUC-equivalent; vs OAI 0.945 @ ~7.2 min: ~0.004 behind.
- Next levers (GPU-bound now): AUC — their JEV labels (+0.002 in their table), 384 px storage, a seed/weight-avg ensemble only if
  it stays near 8 min; runtime — fewer eval windows (94 -> 64 ~ -30% GPU, they saw 94 -> 24 cost 0.006), TensorRT-free tricks.
- JEV labels (riadmohamed42/jev-knee-labels, CC0; HYBRID_labels_scores = 0.95 x hard-swap of stevenleehans/pilkwang public LLM
  labels + 0.05 x their text ensemble; card: 0.921 macro on 74 verified studies). vs nartaa labels_v1_blend (Spearman, 4349):
  ACL 0.76, MCL 0.63, Fracture 0.25, others 0.89-0.98 -> not already inside the blend. `data/labels/nartaa_blend_jev_mean.csv` =
  per-cell mean of the two ("blend + JEV", as their 0.940 -> 0.942 step / "blendjev" checkpoint names). **rv3** = rv2 with it.
- **rv2k64** = rv2 scored on 64 windows instead of 94 (`build_and_push_multi --keval=64`, no retrain): dry run + timing pushed.
- **rv2k64 = 0.938** (57112967) at **6.43 / 6.10 min** (members 342 of 345 s/shard) vs rv2 0.940 @ 7.6-7.9: -0.002 AUC (~-2.4 min
  of credit) for -1.5 min -> a wash / slightly worse on efficiency; keep 94 windows. GPU time fell only to 0.8x for 0.68x the
  windows (fixed per-study cost). rv3 (blend+JEV) training.
- Efficiency LB 10-12 21:29 UTC run (subs through 10-11 21:13): **ohioboy rank 59 / 5726 at 0.938** (rc2/rc5, was 278 on the 10-11 run). rv2 0.940 not in it yet. rv3 gold-58 0.9142 (rv2 0.9165); submitted 22:5x UTC 10-12.
- **Disk cleanup 2026-10-14 (user OK'd):** deleted .work/pkg (models are Kaggle datasets; package_model.py rebuilds), probes/smoke
  dirs, and caches cache2z / cache2altz / cache3altz in BOTH .work/ and the cluster data dir (hard links). Folder 162 -> 74 GB, disk
  46 -> 135 GB free. Restore: `KAGGLE_API_TOKEN=... uv run --with numpy,pandas,zstandard python scripts/fetch_cache.py cache2 4`
  (cache2alt 4, cache3alt 5; shard outputs verified present on Kaggle), then cluster/sync.sh. Held job 201 (cs12_v2) used cache2z
  and would now fail — it's a dead experiment, do not release it.
- rv3 (blend+JEV mean labels) = **0.936** (57121399) < rv2 0.940 -> JEV mean hurts; keep nartaa labels_v1_blend.

## Next levers (2026-10-15, user: "go ahead and explore those options")
- **Weight soup** (`scripts/soup_raptor.py`): rf1/rf2/rf3 = rv2 recipe (v5, nartaa labels) with --final (all 4407 studies incl.
  gold) and seeds 1-3 (Slurm 235-237, NO_HEAD=1), averaged with rv2 -> soup4; chain_soup.sh builds feats+WNN head (post job) and
  dry-runs `multi-submit-soup4`. Same runtime as rv2 by construction.
- **rv4** = rv2 with 24 epochs (holdgold; job 238). **rs1** = rv2 recipe on `coatnet1` = timm coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k
  (41.0M params vs 72.9M, feat 768; job 239) — runtime trade-off. Both chained to package + dry run.
- **RSNA_COMPILE** (infer_multi, default off): torch.compile(dynamic=False) of window-bag members, compiled+autotuned at load.
  Kernel `rsna-knee-timing-cfg5-rv2`: compile 0 vs 1 prob shift (120 studies) + cold 766 timings x2 each.
- **torch.compile: no gain** (timing-cfg5-rv2): members 210-222 vs 214-232 s/shard (~3%), but +~25 s compile per shard -> 9.23 /
  9.16 vs 8.35 / 8.54 min per 1532 (this box; rv2 measured 7.6-7.9 on 10-11 -> ~0.7 min box-to-box). Prob shift max 0.0017.
  RSNA_COMPILE stays off.
- **soup4 = 0.919** (57232088): the weight average of rv2 + rf1-3 BREAKS the model (-0.021). Independent seeds = independently
  initialised attention heads + 16 epochs apart -> different basins; a uniform weight soup lands between them. Dead lever (only
  same-init / same-trajectory soups work, e.g. our last-3-epoch average). Prediction averaging would double GPU (~-0.006 credit).
- **rv4 = 0.939** (57232093, 24 epochs, gold-58 0.919) vs rv2 0.940 -> longer training = noise. rv2 stays the pick.
- **rs1 = 0.927** (57233340, CoAtNet-1 41M, gold-58 0.911) at **7.29 / 6.91 min** (members ~386 vs ~430 s/shard for CoAtNet-2):
  -0.013 AUC for ~-0.7 min -> dead. Smaller backbone saves little because much of the per-study GPU cost is fixed overhead.
- **Summary of the 10-15 round:** soup (0.919), 24 epochs (0.939), torch.compile (slower), CoAtNet-1 (0.927), 64 windows (0.938,
  10-12), JEV labels (0.936, 10-12) — none beat **rv2 = 0.940 @ ~7.8 min**, which stays the efficiency pick.
- New public wave (10-13..15): "0.957" blends = nartaa OAI CoAtNet-384 + heliosli R7 ConvNeXt folds + OrthoFoundation
  (SKM-TEA/KneeXNet) -> questionable + slow. Efficiency LB (subs through 10-13 20:42): ohioboy #56 / 5884 at 0.940.

## Last day (2026-10-22, deadline 23:59 UTC): raw-score ensembles for the 2nd final pick
Efficiency pick stays **rv2 (57088329, 0.940 @ ~7.8 min)**. The 2nd final pick only needs raw AUC (runtime up to 9 h), so build it
from models we already have, plus what the idle desktop GPU can add today.
- Clean gold-58 (holdgold CoAtNets, attention-head logits from stored eval features, z-scored mean): rv2 0.9165, rv4 0.9191,
  rc2 0.9163, rc5 0.9217, rv3 0.9146 -> **5-model mean 0.9237-0.9246** (+0.007 over rv2); nearly every pair beats both members
  (unlike the B0 replicas of 10-02). Adding the weaker rc1/rc3/rc4 (0.906-0.912) dilutes it (all 8: 0.9231).
- Pushed dry runs: **ensc** = rv2 + rv4 + rc2 + rc5 (dual head .75/.25) + rv3 at half weight; **ensx** = ensc + the 8 mix8 CNN
  members at 0.28125/0.09375 each (CoAtNet 60% / CNN 40% of the blend weight).
- Slurm: rf1/rf2/rf3 post jobs (features + WNN head; the seeds from the failed soup, never used as a prediction ensemble) ->
  `chain_pkg.sh` packages them as rsna-knee-rf{1,2,3}. **rh1** = rv2 recipe at **288 px** (crop .8 of the 288 v5 cache, i.e.
  upsampled 230 -> 288; the public authors gained +0.004 going 224 -> 384), holdgold, seed 11.
- Submitted: ensc 57531847 (16:38), **ensx 57532531 (17:03) = 0.943** (new best, +0.003 over rv2; scored in < 1 h), ensr 57532806
  (17:13, ensc + rf1-3 = 8 CoAtNets).
- **rh1** (288 px): 4.0 min/epoch (rv2 2.4), gold-58 by epoch .724 .815 .826 .858 .882 ... .911 (ep 8) ... .908; last-3 avg
  **0.9079** (rv2 0.9165). In the clean gold 5-CoAtNet mean it is neutral (0.9246 -> 0.9245; at double weight 0.9226). 288 px
  (upsampled from 230) is not a lever; rh1-alone dry run dropped.
- Final-blend dry runs pushed 18:00: **ensax** = 8 CoAtNets (ensr) + rh1 + mix8 at 40% of the blend weight (17 members);
  ensac = same without mix8.
- **ensc = 0.943** (57531847, 5 CoAtNets) = ensx: the mix8 CNN family adds nothing visible at 3 dp; the gain over rv2 (0.940) is
  from averaging CoAtNets (gold-58 predicted +0.007, LB gave +0.003). Kaggle was slow on deadline day: ensc took ~2 h to score,
  dry runs queued 30-60 min, and one box loaded each CoAtNet in ~7 min (vs ~2 min earlier).
- **ensac** submitted 19:13 UTC (57535834) = 8 CoAtNets + rh1. ensax (+ mix8, 17 members) NOT submitted: its dry run was still
  running and its scoring could have overrun the deadline. One slot left unused as a spare.
- **Final picks (manual, Kaggle UI):** rv2 57088329 (efficiency: 0.940 @ ~7.8 min; ensembles at 0.943 run ~45 min+, which costs
  ~0.03 AUC-equivalent) + ensx 57532531 (raw score; ties ensc but carries both model families) unless ensr/ensac score >= 0.945.

## Final results (2026-10-23)
- Private scores: rv2 0.922 (public 0.940), ensac 0.927 (0.944), ensx 0.928 (0.943), ensc 0.927 (0.943). Everything dropped
  0.015-0.018 (field median 0.016). ensr finished scoring after the deadline (no score). Final picks were rv2 + ensac.
- Main LB: private rank **3058 / 6425** at 0.927 (public 2769 at 0.944). Private top 0.960 (public 0.970).
- Private leaderboard came from the API's paged leaderboard VIEW (`get_leaderboard`), which switched to private scores by 10-23
  18:23 UTC; the bulk `--download` still returned the public board then.
- **Estimated private efficiency rank ~84** (range 68-119) for rv2, from `scripts/eff_private_estimate.py`: last efficiency
  snapshot (ryanholbrook notebook, run 10-22 21:11 UTC, submissions through 10-21; rv2 = rank 78 / 6275), each team's
  public->private drop applied to its efficiency entry, runtimes inferred from the snapshot ordering (linear-in-rank central case,
  anchored on our 7.8 min). rv2 dropped 0.018 vs the field's 0.016 -> ~6 ranks lost. Caveats: snapshot predates the last day's
  submissions and final selections; a team's efficiency entry is assumed to drop like its best entry. Official efficiency results
  not published yet.
