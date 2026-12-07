# Working notes: how the pipeline was operated

> This was the project README during the competition (last updated 2026-09-12), kept as-is for the Kaggle CLI setup,
> layout and push workflow. Paths are relative to the repo root. Later machinery (local GPU training, distillation,
> CoAtNet members, multi-process inference) is described in [JOURNEY.md](JOURNEY.md) and [../RESULTS.md](../RESULTS.md).

Kaggle competition `rsna-knee-abnormality-detection`, Kaggle user `ohioboy`.
Goal: an Efficiency Track entry built on a weightless neural network (WNN), trained on Kaggle.

## Kaggle CLI
The CLI reads `KAGGLE_API_TOKEN`; this shell exports `KAGGLE_API_KEY`, so:
```bash
export KAGGLE_API_TOKEN="$KAGGLE_API_KEY"
uvx kaggle competitions files            # default competition is already configured
```

## Layout
- `kaggle/preprocess/preprocess.py` — DICOM → uint8 cache `[n, 6 slots, 32, 192, 192]` per study.
  Slots: (Sag,FS) (Sag,nonFS) (Cor,FS) (Cor,nonFS) (Ax,FS) (Ax,nonFS). Written as memmap `.npy` shards.
- `kaggle/preprocess/build_and_push.py N [limit] [--shards a,b]` — stamps shard constants into the script and pushes one private kernel per shard (`rsna-knee-cache-shard-<k>`; `-probe-` when a limit is given).
- `scripts/eval_labels.py <scratch>` — scores public report-derived label tables against the 58 gold studies and writes `data/labels/weak_labels_avg.csv`.
- `data/labels/` — `gold_58.csv` (official labels), `weak_labels_avg.csv` (mean of stevenleehans v4 blend and pilkwang v2, both CC0; 0.889 macro AUC vs gold; 0.5 = report silent).

## Key facts (verified 2026-09-09)
- Data mounts at `/kaggle/input/competitions/rsna-knee-abnormality-detection/`; train_series is 526 GB / 819k slices / 4407 studies. Only 58 studies are labelled.
- CPU notebook: 4 vCPU, 31 GB RAM, 20 GB saved output, 12 h/session, ~5 concurrent sessions. Scoring reruns use the notebook's own machine type.
- Efficiency score = AUC/(Benchmark − maxAUC) + runtime/32400, minimised. Benchmark = sample_submission = 0.5, maxAUC = best public score (0.954), so E = −2.203·AUC + runtime/32400 and **0.01 AUC = 11.9 min of runtime**. Our ~19 min inference uses 3.6 % of the budget, so runtime is effectively free — spend it on accuracy (see ../RESULTS.md "Efficiency leaderboard economics").
- Submission notebooks: ≤ 9 h, no internet. JPEG-Lossless/JPEG2000 codecs (pylibjpeg, gdcm) are not preinstalled — ship wheels as a dataset.
- Two training DICOMs have truncated pixel data; the preprocessor skips unreadable slices.

## Layout (continued)
- `kaggle/train/train_wnn.py` — pixel-level WNN trainer (NB / SGD tuple models, 2-layer DWN, 3D-CNN reference); `build_and_push.py <suffix> [--gpu] [--from-shards] -- <args>` bundles + pushes it as kernel `rsna-knee-wnn-<suffix>`; `--final` exports `model.npz`.
- `kaggle/feats/extract_feats.py` — frozen backbone slice features from the cache (kernel `rsna-knee-feats-<backbone>[-d32]`); `train_feat.py` — heads on those features (LR reference, NB/SGD tuple WNN), `--final` exports `head.npz`; `build_and_push_head.py`.
- `kaggle/infer/infer.py` (pixel WNN) and `infer_feat.py` (hybrid) — submission kernels; `build_and_push*.py` push them with the right sources. Globs are depth-bounded on purpose: a recursive glob over `/kaggle/input` walks the 819k-file competition mount (cost 8 min).
- `scripts/klog.py <owner/kernel> [regex]` — print a kernel's run log. `RESULTS.md` — every experiment and submission with numbers.
- Kaggle assets (all private, user ohioboy): datasets `rsna-knee-cache` (31 GB uint8 cache), `rsna-knee-labels`, `rsna-knee-wheels` (pylibjpeg/gdcm wheels for offline codec install); cache shard kernels `rsna-knee-cache-shard-{0,1,2}`.

## Workflow
1. Cache: `python kaggle/preprocess/build_and_push.py 3` (3 shards, ~16 min each) → `kaggle/collect` publishes them as a dataset.
2. Pixel WNN: `python kaggle/train/build_and_push.py <name> --from-shards -- --model sgd --pool 2 --size 64 --T 15 ...`; add `--final` for the export.
3. Hybrid: `python kaggle/feats/build_and_push.py resnet18` (GPU, ~6 min) → `python kaggle/feats/build_and_push_head.py <name> resnet18 -- --model sgd --nbits 4 ...` (add `--final`).
4. Submit: `python kaggle/infer/build_and_push_feat.py <sfx> rsna-knee-feats-resnet18 rsna-knee-fhead-<final>` → dry run on the 3 public studies → `kaggle competitions submit -k ohioboy/<kernel> -v <ver> -f submission.csv -m "..."`.

## Status (2026-09-10 morning)
Public LB: pixel WNN 0.698 (25 ep) → 0.732 (100 ep, T15); hybrid (ResNet18 features → 8-bit WNN head) 0.756; hybrid with 4-bit head **0.778**. See [../RESULTS.md](../RESULTS.md).
