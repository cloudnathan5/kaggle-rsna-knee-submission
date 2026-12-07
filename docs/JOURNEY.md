# How the entry was built (2026-09-09 → 2026-10-22)

A chronological account of the competition, compiled from the lab notebook
([`RESULTS.md`](../RESULTS.md), Sep 9 – Oct 23), the 51 submission descriptions
([`SUBMISSIONS.md`](SUBMISSIONS.md)), and the final Kaggle leaderboard exports
([`kaggle-history/`](../kaggle-history)). Numbers are quoted directly from those records.

**Outcome:** efficiency track **#82 of 6,213** with `rv2` (private AUC 0.92219, scored in 478 s).
Best private AUC was 0.928 (`ensx`), a 45–60 min ensemble that would have ranked far lower on efficiency.

| | public | private |
|---|---|---|
| first submission, pure weightless network (Sep 10) | 0.698 | 0.674 |
| frozen ResNet18 features → weightless head (Sep 10) | 0.778 | 0.763 |
| fine-tuned backbones → weightless heads (Sep 11) | 0.905 | 0.890 |
| all data + dual CNN/weightless head (Sep 19) | 0.920 | 0.903 |
| distilled students, 16 epochs (Sep 28) | 0.925 | 0.910 |
| architecture-diverse students (Oct 5) | 0.934 | 0.918 |
| **CoAtNet-2, one model, efficiency entry `rv2` (Oct 12)** | **0.940** | **0.922** |
| final-day ensembles (Oct 22) | 0.944 | 0.928 |

---

## The problem

- **Task.** For each knee MRI study, predict 12 findings: ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA,
  Lateral OA, PF OA, Effusion, Synovitis, Baker's cyst, Contusion, Fracture. The metric is macro AUC.
- **Data.** 4,407 training studies, 24,371 series, ~819k DICOM slices, 526 GB. Only **58 studies carry radiologist
  labels** ("gold-58"). Everything else has a free-text report, so the training labels have to be read out of the
  reports (weak labels).
- **Submission.** A notebook re-run on hidden test data (~1,532 studies) with no internet and a 9 h limit.
  JPEG-Lossless and JPEG2000 codecs are not preinstalled, so they ship as a wheels dataset.
- **Efficiency track.** `E = AUC / (benchmark − maxAUC) + runtime_s / 32400`, lower is better. With the benchmark at 0.5
  and the final private maxAUC at 0.9608, this works out to **E = −2.170·AUC + t/32400**, so 0.01 AUC is worth about
  11.7 minutes of runtime. Early on that meant runtime was nearly free compared with accuracy. It stopped being free
  once an ensemble ran close to an hour.
- **Self-imposed constraint.** The plan was an efficiency entry built around a **weightless neural network** (WNN), an
  n-tuple / lookup-table classifier. Starting with the dual-head submissions, every model emitted a WNN head next to its
  CNN head (logits mixed 0.75 / 0.25 from a single backbone pass). The only exceptions were the CNN-only reference runs.

## 0. Infrastructure (Sep 9–10)

- **Volume cache.** [`kaggle/preprocess/preprocess.py`](../kaggle/preprocess/preprocess.py) turns the raw DICOM mount into
  uint8 volumes per study, one per (plane, fat-suppressed) "slot". It runs as sharded private CPU kernels (~16 min per
  shard), and [`kaggle/collect`](../kaggle/collect) publishes the shards as one private dataset. Cache versions over the
  competition:

  | cache | geometry | notes |
  |---|---|---|
  | v1 | 6 slots × 32 × 192 px | 31 GB, first experiments |
  | v2 | 256 px centre crop, 40 slices | +0.007–0.011 val over 192 px |
  | v3 | 150 mm physical crop (PixelSpacing), 256 px, 48 slices | scale-consistent framing |
  | v4 | 150 mm, 384 px, 32 slices | 104 GB; 2.25× the GPU time for no gain |
  | v2alt / v3alt | second-choice series per slot | duplicate-series augmentation |
  | v5 | public reader (see phase 8), 288 px, 96 slices, 140 mm | CoAtNet members |

- **Bounded globs.** A recursive glob over `/kaggle/input` walked the 819k-file competition mount and took 515 s of a
  3-study dry run. Bounding the glob depth cut that to 17 s.
- **Weak labels.** The mean of two public CC0 report-derived tables (stevenleehans v4, pilkwang v2) scored **0.889 macro
  AUC against gold-58**. A cell at exactly 0.5 means the report is silent on that finding, and those cells are masked
  out of the loss.

## 1. Pure weightless network on pixels (Sep 9–10) → LB 0.698 / 0.732

[`kaggle/train/train_wnn.py`](../kaggle/train/train_wnn.py): thermometer-encode the downsampled volumes into bits; each of
N neurons reads n bits from a local 3D window, and the n bits form an address into its own table. Two ways to fill the
tables: closed-form WiSARD-style naive Bayes, or entries learned with sparse Adam on an EmbeddingBag mean.

- What helped: a 64 px crop at pool 2 (+1.4 points over pool 3), more epochs (the gain comes from epochs, not
  neurons), and a finer thermometer (T=15).
- What didn't: bigger tuples, more neurons, a 2-layer DWN, edge/difference bits, shift augmentation, multi-scale input.
- A 3D-CNN reference on the same input reached 0.765 val against the best pixel WNN's 0.739, so the pixel WNN had a
  low ceiling. LB: 0.698 → 0.732 (100 epochs).

## 2. Frozen ImageNet features → weightless head (Sep 10) → LB 0.778

Per-slice ImageNet ResNet18 features, mean+max pooled per slot, then a WNN tuple head on thermometer-encoded features.
**4-bit tuples were the sweet spot** (n=4: 0.782 val; n=8: 0.766; n=2: 0.775). ResNet50 and RadImageNet features
scored lower. The head plateaued around 0.78 whatever its size or the slice count, so the features were the bottleneck.

## 3. Fine-tuned 2.5D backbones → weightless heads (Sep 10–12) → LB 0.905

[`kaggle/feats/finetune.py`](../kaggle/feats/finetune.py): one shared 2D backbone runs over 5 slots × 16 slices, with
mean+max pooling per slot and masked BCE on the weak labels. The WNN head is then trained on the frozen fine-tuned
features ([`train_feat.py`](../kaggle/feats/train_feat.py)).

- ResNet18 at 8 epochs: 0.822 val; at 16: 0.854. A WNN head on its features reached 0.858, **slightly above the CNN's
  own head**.
- EfficientNet-B0 was the best backbone (0.864). **Adjacent-slice triplets** as the 3 input channels helped
  (0.871 → 0.875 val, 0.865 → ~0.88 gold) and trained faster (16.6 vs 24.6 min/epoch).
- Equal-weight blends of 4–6 WNN heads: LB **0.905–0.907**, up from 0.778.

## 4. What does the weightless head cost? (Sep 12–18) → LB 0.916–0.917

- A CNN-head-only reference (`cnn2`) scored **0.916** against 0.907 for the WNN-head blend, so the WNN head cost about
  0.01.
- Training the LUT head jointly with the backbone (straight-through bits, EFD gradients) failed: 0.763 val.
- **Dual head:** emit both heads from one backbone pass and mix the logits. On one backbone this was a consistent
  +0.003–0.004 val. On the LB, `hyb4` scored 0.916 against `cnn4`'s 0.917, inside the noise.
- **Efficiency economics** (from the public efficiency-LB dump): at ~19 min of inference, runtime used 3.6 % of the
  budget, and placement was driven almost entirely by runtime. Auto-selection picks the best *public* score, so the
  efficiency-optimal submission had to be selected by hand at the deadline.
- **Dead levers:** slice coverage (16 triplet windows already tile the volume; 32 would be redundant) and resolution
  (384 px gave −0.017 val at 2.25× the GPU time).

## 5. More data, better labels, duplicate series (Sep 19–24) → LB 0.920–0.922

- **`--final`** (train on all 4,407 studies, +27 % data): `hyb2f` reached **0.920** with two members, the first hybrid
  to beat the CNN-only baseline. A `--holdgold` mode followed, so the 58 gold studies stayed a clean yardstick.
- **LLM relabelling.** 1,000 reports were relabelled by an Opus-class model, blind and anonymised, using the host's
  published criteria. It won on 8 of 12 labels (Fracture +0.093, PF OA +0.071). The **hybrid table** takes those 8
  labels, rank-preserving quantile-recalibrated to fix the model's under-calling. Other labellers compared on gold-58:
  Sonnet 0.903, Qwen3.8-27B 0.870–0.890, GLM-5.3 below the weak table, Haiku unusable (0.589). A TF-IDF model distilled
  from the 1,000 Opus labels scored *below* the weak table.
- **Duplicate-series recovery:** 12.5 % of series were dropped as second candidates for a slot. They came back as a
  cache used for augmentation (`--alt_p 0.5`).
- **The yardstick lesson.** Labels plus duplicate series added +0.027 on gold-58 and **+0.000 on the LB** (`hyb2x`).
  Gold-58 is small, non-random, and partly used to choose the labels, so it cannot resolve effects this size. After this,
  every lever went through a single-variable LB test.
- Flip TTA and 4 members: +0.001 / +0.002 on the LB, each worse on efficiency.

## 6. Distillation, local GPUs and a decoder bug (Sep 24–29) → LB 0.925

- **Local training.** An RTX PRO 6000 Blackwell desktop trained ~9× faster than a Kaggle T4. The v3 cache came down as
  per-study zstd (69 → 27 GB), and [`scripts/train_local.py`](../scripts/train_local.py) mirrored the Kaggle trainer. A
  local re-run reproduced Kaggle's epoch curve. A **DGX Spark** ran a second queue in parallel,
  using a hang watchdog that kills and retries any run whose log goes silent
  for 15 min.
- **Teacher.** A 5-fold ensemble of EfficientNet-B0, EfficientNetV2-S and ConvNeXt-T produced out-of-fold soft labels.
  A 3-architecture ensemble beat B0 by +0.012 val, 95 % CI [+0.008, +0.017]. B0 students trained on
  0.5·weak + 0.5·teacher.
- **Bug found 2026-09-25.** Inference decoded v3-trained members with the v2 framing, a centre crop of the scanner field
  of view instead of the 150 mm physical crop. After the fix, the decoder matched the training cache byte for byte.
  Replaying the old framing offline put the cost at ~0.001–0.002 on the LB.
- **Single-variable tests on the LB:** `stx` (distillation only, vs `hyb2xv`) +0.002 → 0.922; `stxdh` (WNN heads on the
  distilled targets) ±0; `sta8` (α 0.8) −0.002; **`ste16` (16 epochs) +0.003 → 0.925** (private 0.910 vs 0.906).
- **Round-2 teacher** (V2-S + ConvNeXt retrained with distillation): `str2v16` 0.924 against a same-platform control
  `str1e16` at 0.923, so no real gain.

## 7. Architecture-diverse students and a faster pipeline (Oct 2–7) → LB 0.934

- Six B0 students averaged (`ens6`) scored 0.925, no better than two. Swapping the extra pairs for ConvNeXt-T and
  EfficientNetV2-S students (`mix6`) gave **0.933**. **Architecture diversity was the lever, not replicas.**
  Adding a ResNet-50 pair (`mix8`) gave 0.934 / 0.918.
- **Inference engineering** (the `rsna-knee-timing-*` kernels): 8 decode workers (DICOM decode is bound by storage
  latency), one process per T4 with a coordinator blending all studies, and a bounded decode-ahead queue. An unbounded
  queue grew to 19 GB. Three submissions errored during scoring, from Kaggle's new py3.13 image plus GPU kernels
  running at the same time. Pinning the py3.12 image fixed it.
- An Opus relabel of all 4,407 reports plus a new teacher (`mix8n`): 0.928 public, private unchanged (0.918). The label
  lever was exhausted.

## 8. CoAtNet-2 from a public recipe (Oct 10–15) → LB 0.940

- A CoAtNet-2 student with an attention head (`cs1`) scored 0.929 on its own, competitive with the best CNN.
- **`rc1`** replicated a public "clean" CoAtNet-2 recipe ([`scripts/train_raptor.py`](../scripts/train_raptor.py)): 224 px, 12 training / 94 evaluation windows, crop 0.8,
  pos-weighted BCE, last-3-epoch average, 16 epochs. Single model 0.932. Layering this project's levers on top:

  | entry | change vs rc1 | public | private |
  |---|---|---|---|
  | rc2 | public label table (nartaa `labels_v1_blend`) | 0.938 | **0.923** |
  | rc3 | + round-2 teacher, α 0.5 | 0.933 | 0.917 |
  | rc4 | + duplicate-series aug | 0.933 | 0.919 |
  | rc5 | all of the above | 0.938 | 0.922 |

  The public label table transferred to the new recipe. This project's teacher and duplicate-series augmentation added
  ~+0.001 public each, and nothing on top of the public labels (rc5 vs rc2).
- **`rv2`** vendored the public notebook's DICOM reader ([`kaggle/infer/fastread_pub.py`](../kaggle/infer/fastread_pub.py)) for both the training cache (v5, [`kaggle/preprocess/preprocess_v5.py`](../kaggle/preprocess/preprocess_v5.py)) and inference ([`kaggle/infer/infer_multi.py`](../kaggle/infer/infer_multi.py)), so
  preprocessing was the same code in both: **0.940 public / 0.922 private, one model**, still with the dual
  CNN + weightless head. Scored runtime **478 s**. This became the efficiency entry.
- Follow-ups: 64 instead of 94 windows 0.938; blended label tables 0.936; 24 epochs 0.939; CoAtNet-1 0.927.
  A **weight soup** of four seeds scored 0.919: averaging the weights of independently trained models does not work.

## 9. Final-day ensembles (Oct 22) → LB 0.944

Prediction-space ensembles of the CoAtNet-2 members: `ensc` (5) 0.943 / 0.927, `ensx` (+ the 8 CNN students, 60/40)
**0.943 / 0.928**, `ensac` (9, including a 288 px member) **0.944** / 0.927. At ~45–60 min of runtime these give
E ≈ −1.90 to −1.93, against −1.987 for `rv2` (estimated rank ~270–410 against #82), so they only make sense as
raw-score entries.

## Final standing

- **Efficiency leaderboard (private): #82 of 6,213.** `rv2`, AUC 0.92219, 478 s, E = −1.9866. The winner had 0.955 at
  300 s. Of the 81 teams above, only one had a lower AUC. 3,128 teams scored a higher private AUC, but nearly all of
  them ran slower ([`kaggle-history/efficiency_leaderboard_top100.csv`](../kaggle-history/efficiency_leaderboard_top100.csv)).
- **Main leaderboard:** Kaggle reports rank 2,987 of 6,299.
- **Public → private** dropped a steady 0.016 on average (range 0.010–0.021, r = 0.97 since Sep 19), so decisions made
  on the public LB held up on private.

## Lessons

1. **Know what the yardstick can resolve.** Gold-58 swung ±0.01 between epochs of a single run and once reported +0.027
   for a change worth 0.000 on the LB. The LB itself was only good to about ±0.002. What worked was changing one
   variable per LB test.
2. **Data and labels first, then architecture.** Data and label work (Sep 19–27) moved the LB from 0.917 to 0.922.
   Architecture diversity moved it to 0.934, and a stronger public recipe (CoAtNet-2) to 0.940. Coverage, resolution,
   TTA and extra replicas were all dead ends.
3. **Check preprocessing parity byte for byte.** The geometry bug survived two weeks because the parity check predated
   the cache that had the bug.
4. **On this efficiency formula, runtime is nearly free until it isn't.** A single strong model at ~8 min beat every
   ensemble.
5. **The weightless head never led on score.** A WNN head on frozen fine-tuned features cost about 0.01 against a CNN
   head. Mixed in at 0.25 from the same pass, it was score-neutral at ~zero runtime cost, which is how it stayed in
   every final entry.
