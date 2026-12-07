# Submission history

All 51 submissions to `rsna-knee-abnormality-detection`, exported from the Kaggle API on 2026-11-15
(raw export: [`kaggle-history/submissions.csv`](../kaggle-history/submissions.csv)). Descriptions are the ones written at
submission time, lightly trimmed. Scores are macro AUC over the 12 findings; private scores were revealed after the
2026-10-22 deadline.

**Efficiency-track entry:** `rv2` (57088329), private 0.92219, scored in 478 s -> efficiency rank **82 / 6213**.
Best private score overall: `ensx`, 0.928 (a ~45-60 min ensemble, too slow to help on the efficiency track).


## 1. Pure weightless network on pixels

n-tuple / LUT network straight on thermometer-encoded voxels.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-09-10 05:10 | 56137695 | `pixel WNN` | **0.698** | 0.674 | pool2 crop64 T7, 50k x 8-bit tuples, sgd 25ep, all labelled studies |

## 2. Frozen ImageNet features -> weightless head

ResNet18 slice features, WNN tuple head; 4-bit tuples were the sweet spot.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-09-10 05:24 | 56137840 | `hybrid` | **0.756** | 0.730 | frozen ImageNet ResNet18 slice features (meanmax/slot) -> WNN tuple head (T8, 20k x 8-bit), 30ep, T4 |
| 2026-09-10 06:02 | 56138420 | `hybrid v2` | **0.778** | 0.763 | frozen ImageNet ResNet18 features -> WNN tuple head (T8, 20k x 4-bit), 50ep, T4 |
| 2026-09-10 07:30 | 56139908 | `pixel WNN v2` | 0.732 | 0.714 | pool2 crop64 T15, 50k x 8-bit tuples, sgd 100ep, all labelled studies, CPU |
| 2026-09-10 07:51 | 56140218 | `ensemble` | 0.778 | 0.762 | 0.7 z(hybrid ResNet18->WNN n=4 head) + 0.3 z(pixel WNN T15 100ep), T4 |

## 3. Fine-tuned 2.5D backbones -> weightless heads

Backbones fine-tuned on weak labels, WNN heads on their frozen features.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-09-11 22:46 | 56173551 | `blend4 equal` | **0.905** | 0.890 | WNN heads on ft ResNet18@192, ResNet18@256, EffB0@256, EffB0@256+triplets (CV 0.878 val / 0.869 gold) |
| 2026-09-12 12:57 | 56185901 | `eff4` | **0.906** | 0.889 | 4 EffB0 WNN heads (25ep v2+v3, 10ep v2+v3 triplets), equal (CV 0.876 val / 0.881 gold) |
| 2026-09-12 12:58 | 56185909 | `all6` | **0.907** | 0.891 | 4 EffB0 + 2 ResNet18 WNN heads, equal (CV 0.879 val / 0.878 gold) |

## 4. CNN-head references and the dual head

Measured what the weightless head costs; one backbone pass feeding both heads.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-09-12 14:06 | 56186961 | `REFERENCE (no WNN)` | **0.916** | 0.895 | 2 long EffB0 with their own CNN heads, equal — measures what the weightless head costs |
| 2026-09-12 19:53 | 56192105 | `cnn4` | **0.917** | 0.898 | 4 fine-tuned EffB0 with their own CNN heads, equal (2x25ep + 2x10ep, triplets, v2+v3 caches) |
| 2026-09-18 12:54 | 56330626 | `hyb4 HYBRID` | 0.916 | 0.898 | 4 EffB0, each emitting BOTH its CNN head (w .75) and a weightless tuple head (w .25) from ONE backbone pass; OOF val 0.8844 vs 0.8836 CNN-only |

## 5. More data, better labels, duplicate series

--final on all 4407 studies, Opus relabel (hybrid table), second-choice series aug.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-09-19 20:15 | 56370776 | `hyb2f` | **0.920** | 0.903 | 2x EffB0 trained on ALL 4407 studies (--final, +27% data incl. 58 gold), each emitting CNN head (w .75) + weightless tuple head (w .25) from ONE backbone pass; v2+v3 caches, res 256 |
| 2026-09-23 19:04 | 56501978 | `hyb2x` | 0.920 | 0.905 | 2x EffB0 on all 4407 (--final, 8ep), hybrid labels (1000 studies Opus-relabelled on 8 labels, quantile-recalibrated) + alt-series augmentation (p=0.5); CNN head w.75 + weightless tuple head w.25 from ONE pass; offline k0->k2 +0.027 gold |
| 2026-09-24 11:26 | 56520012 | `hyb2xf` | **0.921** | 0.906 | hyb2x (2x EffB0, hybrid labels + alt series, dual head .75/.25) + left-right FLIP TTA, logits averaged per head. ~+3.8 min runtime; needs >=0.924 to win on efficiency |
| 2026-09-24 11:26 | 56520013 | `hyb4fx` | **0.922** | 0.907 | hyb2f + hyb2x members (4x EffB0: eb0f2, eb0f3, eb0x2, eb0x3), dual head .75/.25 each, one pass per member, no TTA. ~+4.6 min; needs >=0.924 to win on efficiency |

## 6. Knowledge distillation

5-fold 3-architecture teacher -> EffB0 students via OOF soft labels.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-09-25 09:43 | 56547346 | `stu3` | 0.919 | 0.903 | 2x EffB0 STUDENTS (seeds 0/1) distilled from a 5-fold 3-arch teacher (B0+EffNetV2-S+ConvNeXt-T, OOF soft labels, alpha .5), trained locally on all 4407 (v3 cache); dual head CNN .75 + WNN .25, one pass; FIXED v3 decode (150mm crop) |
| 2026-09-27 17:08 | 56614747 | `hyb2xv` | 0.920 | 0.906 | hyb2x members unchanged (eb0x2 v2 + eb0x3 v3, dual head CNN .75 + WNN .25, one pass) with ONLY the v3 decoder fix (150mm physical crop). Clean baseline for stx (hyb2x + teacher) |
| 2026-09-27 21:33 | 56619819 | `stx` | 0.922 | 0.906 | hyb2x recipe EXACTLY (2x EffB0 --final 8ep, v2+v2alt / v3+v3alt, hybrid labels, alt_p .5, dual head CNN .75 + WNN .25, fixed decoder) + 3-arch teacher OOF soft labels (alpha .5). Only change vs hyb2xv (0.920) = distillation |
| 2026-09-28 07:24 | 56633245 | `stxdh` | 0.922 | 0.906 | stx backbones unchanged; WEIGHTLESS heads re-trained on the distilled targets (hybrid labels + 3-arch teacher, alpha .5, no mask) instead of weak_labels_avg. Dual head CNN .75 + WNN .25, fixed decoder + flat/nested mount fix. Only change vs stx (0.922) = WN... |
| 2026-09-28 08:03 | 56634272 | `sta8` | 0.920 | 0.905 | stx recipe exactly (2x EffB0 --final 8ep, v2+v2alt / v3+v3alt, hybrid labels, alt_p .5, dual head CNN .75 + WNN .25) but distillation ALPHA 0.8 (was .5). Only change vs stx (0.922) = alpha |
| 2026-09-28 22:06 | 56653286 | `ste16` | **0.925** | 0.910 | stx recipe exactly (2x EffB0 --final, v2+v2alt / v3+v3alt, hybrid labels, teacher3 alpha .5, dual head CNN .75 + WNN .25) but 16 EPOCHS (was 8). Only change vs stx (0.922) = student training length |
| 2026-09-29 10:54 | 56672783 | `str2v16` | 0.924 | 0.910 | ste16 recipe (2x EffB0 --final 16 ep, v2+v2alt / v3+v3alt, hybrid labels, alpha .5, dual head .75/.25) distilled from the ROUND-2 teacher r2v (V2-S r2 + ConvNeXt r2; gold 0.9040 vs 0.9019), trained locally on the desktop. Compare: ste16 0.925 (Kaggle-traine... |
| 2026-09-29 12:37 | 56675492 | `str1e16 CONTROL` | 0.923 | 0.909 | identical to ste16 (round-1 teacher3, 16 ep, v2+v2alt / v3+v3alt, hybrid, alpha .5, dual head) but trained locally on the desktop like str2v16 (0.924). Isolates teacher r2v vs platform |

## 7. Architecture-diverse students

B0 + ConvNeXt-T + EffNetV2-S + ResNet-50 students; fast multi-process inference.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-10-02 10:02 | 56771422 | `ens6` | 0.925 | 0.911 | 6 EffB0 16-epoch students = ste16 pair (Kaggle, teacher3) + str1e16 pair (desktop, teacher3) + str2v16 pair (desktop, teacher r2v); dual head .75/.25 each; replica averaging, decode-bound so ~same runtime |
| 2026-10-02 10:04 | 56771454 | `mix6` | **0.933** | 0.917 | ARCHITECTURE-DIVERSE students, equal weight per arch: 2x EffB0 (ste16 pair) + 2x ConvNeXt-T + 2x EffNetV2-S (16 ep, teacher r2v, v2+v2alt / v3+v3alt, hybrid, alpha .5); dual head CNN .75 + WNN .25 each |
| 2026-10-05 17:23 | 56857988 | `mix6f` | ERROR | - | mix6 members unchanged (2x B0 ste16 + 2x ConvNeXt-T cnx16 + 2x EffNetV2-S vs16, dual head .75/.25), FAST pipeline only: Pool(8) decode niced + 8-thread prefetch, normalise-after-index. Dry-run submission.csv byte-identical to mix6 (max diff 0.0); runtime ~2... |
| 2026-10-05 18:09 | 56858840 | `mix6s` | ERROR | - | mix6 members unchanged, ONE PROCESS PER T4 (studies split, coordinator blends over all studies) + fast decode + cp313 codec wheels. Dry run byte-identical to mix6 (max diff 0.0); timing 2 shards 15.9-18.0 min vs 21.9-22.4 single process (mix6f) |
| 2026-10-05 19:09 | 56860040 | `mix6b` | ERROR | - | mix6 members unchanged; one process per T4 + fast decode + BOUNDED decode-ahead queue (mix6f config grew to 19 GB unbounded) + cp313 codec wheels. Dry run byte-identical to mix6; full-scale test 1532 cold studies 15.5 min, peak 9.8 GB. (mix6f/mix6s scoring... |
| 2026-10-05 19:14 | 56860118 | `mix6b v4` | 0.933 | 0.917 | same as mix6b v3 (mix6 members, 1 process per T4, bounded decode queue) but PINNED to the py3.12 docker image (37c64f) that ens6/mix6 scored on; all 3 submissions built on the new py3.13 image (2757e0) returned 'A system error'. Dry run byte-identical to mix6 |
| 2026-10-05 22:39 | 56862931 | `mix8` | **0.934** | 0.918 | mix6 (2x B0 ste16 + 2x ConvNeXt-T cnx16 + 2x EffNetV2-S vs16) + 2x ResNet-50 r50s16 (4th arch family; 16 ep distilled from teacher r2v, v2+v2alt / v3+v3alt, hybrid, alpha .5); dual head .75/.25 each, equal weight per member; 1 process per T4, bounded queue,... |
| 2026-10-07 12:41 | 56911023 | `mix8n` | 0.928 | 0.918 | mix8 recipe (2x B0, 2x ConvNeXt-T, 2x EffNetV2-S, 2x ResNet-50; 16 ep, --final, alt aug, dual head .75/.25) retrained on the FULL Opus relabel (weak_labels_hybrid_full: Opus labels for all 4407 studies, 8 win labels) + new teacher tn1 (B0/V2-S/ConvNeXt x5 f... |

## 8. CoAtNet-2 (public clean recipe)

Replicated a public CoAtNet-2 recipe, then layered our labels/teacher/alt series and the v5 reader.

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-10-10 10:05 | 57039058 | `mix9` | 0.934 | 0.920 | mix8 + CoAtNet-2 attn-head student cs12_v3 (1.5/0.5) |
| 2026-10-10 10:32 | 57039650 | `cs1` | 0.929 | 0.916 | CoAtNet-2 attn-head student cs12_v3 ALONE (dual head .75/.25), diagnostic |
| 2026-10-10 11:16 | 57040582 | `cnx1` | 0.930 | 0.915 | ConvNeXt-T linear-head student cnx16_v3 ALONE (baseline for attn-head test cnxa1) |
| 2026-10-10 12:34 | 57042333 | `cnxa1` | 0.928 | 0.918 | ConvNeXt-T + per-finding attention head (cnxa16_v3, cnx16_v3 recipe otherwise) ALONE; pair with cnx1 0.930 |
| 2026-10-10 13:35 | 57043640 | `rc1` | 0.932 | 0.916 | public clean CoAtNet recipe replicated (coatnet2@224, k12 train/94 eval windows, crop .8, imagenet, pos_weight BCE, last-3 avg, 16 ep), our hybrid labels, no OAI; dual head .75/.25 |
| 2026-10-11 00:01 | 57055241 | `rc5` | **0.938** | 0.922 | clean CoAtNet recipe (rc1) + their labels + r2v teacher .5 + alt aug .5; fast reader; dual head |
| 2026-10-11 00:01 | 57055276 | `rc2` | 0.938 | 0.923 | rc1 + their label table (nartaa labels_v1_blend); fast reader; dual head |
| 2026-10-11 00:01 | 57055305 | `rc3` | 0.933 | 0.917 | rc1 + r2v teacher alpha .5; fast reader; dual head |
| 2026-10-11 00:01 | 57055336 | `rc4` | 0.933 | 0.919 | rc1 + alt-series aug .5; fast reader; dual head |
| 2026-10-11 00:01 | 57055355 | `rx1` | 0.923 | 0.911 | clean recipe on ConvNeXt-T (cnx16_v3 labels/teacher/alt); fast reader; dual head |
| 2026-10-12 00:01 | 57088329 | `rv2` **(efficiency entry)** | **0.940** | 0.922 | rc2 recipe (clean CoAtNet, their labels) on the v5 cache = public reader vendored for training AND inference; dual head |
| 2026-10-12 16:29 | 57112967 | `rv2k64` | 0.938 | 0.921 | rv2 scored on 64 windows instead of 94 (no retrain), runtime test |
| 2026-10-12 22:51 | 57121399 | `rv3` | 0.936 | 0.920 | rv2 (v5 cache, clean CoAtNet recipe) with blend+JEV labels (per-cell mean of nartaa labels_v1_blend and JEV HYBRID scores) |
| 2026-10-15 13:29 | 57232088 | `soup4` | 0.919 | 0.902 | weight average of rv2 + rf1-3 (rv2 recipe, all data, seeds 1-3), one CoAtNet, same runtime as rv2 |
| 2026-10-15 13:29 | 57232093 | `rv4` | 0.939 | 0.922 | rv2 recipe with 24 epochs (holdgold, gold-58 0.919) |
| 2026-10-15 14:09 | 57233340 | `rs1` | 0.927 | 0.912 | rv2 recipe on CoAtNet-1 (coatnet_rmlp_1_rw2, 41M params) - runtime trade-off |

## 9. Final-day ensembles

Prediction-space ensembles of CoAtNet-2 members (+ the CNN students).

| date (UTC) | id | entry | public | private | what changed |
|---|---|---|---|---|---|
| 2026-10-22 16:38 | 57531847 | `ensc` | **0.943** | 0.927 | 5 CoAtNet-2 prediction ensemble (rv2 + rv4 + rc2 + rc5 full weight, rv3 half), dual head .75/.25 each; raw-score entry (runtime ~45-60 min). Clean gold-58: 0.9246 vs rv2 0.9165 |
| 2026-10-22 17:03 | 57532531 | `ensx` | 0.943 | 0.928 | ensc (5 CoAtNet-2) + mix8 (8 CNN students: 2x B0, ConvNeXt-T, V2-S, R50) at 60/40 CoAtNet/CNN blend weight; dual head .75/.25 each; raw-score entry |
| 2026-10-22 17:13 | 57532806 | `ensr` | - | - | 8 CoAtNet-2 prediction ensemble = ensc + rf1/rf2/rf3 (rv2 recipe, all 4407 studies, seeds 1-3; the soup4 seeds, now averaged in prediction space), dual head .75/.25; raw-score entry |
| 2026-10-22 19:13 | 57535834 | `ensac` | **0.944** | 0.927 | 9 CoAtNet-2 prediction ensemble = ensr (rv2, rv4, rc2, rc5, rf1-3, rv3 half) + rh1 (288 px); dual head .75/.25; raw-score entry |

Bold public scores mark a new personal best at the time of submission.
Three `mix6*` entries errored during scoring (see phase 7): the new py3.13 Kaggle image plus concurrent GPU kernels;
pinning the py3.12 image fixed it (`mix6b` v4).
