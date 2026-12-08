# RSNA Knee Abnormality Detection 2026 — Efficiency Track Submission

Code, training/inference pipeline, lab notebook, and competition write-up for my entry in the Kaggle competition
[`rsna-knee-abnormality-detection`](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
(Sep 9 – Oct 22, 2026; Kaggle user `ohioboy`).

**Result: #82 of 6,213 on the private efficiency leaderboard.** The efficiency entry (`rv2`) is a single fine-tuned
CoAtNet-2 with a dual CNN + weightless (n-tuple / LUT) head: **0.92219 private macro AUC** (0.940 public) in **478 s**
total scoring time on Kaggle's 2× T4 (`E = -1.9866`). My best raw private score was **0.928** (`ensx`, 13-member
ensemble; 0.944 public with `ensac`).

![public LB over time](docs/lb_progress.svg)

## Public Kaggle notebooks & model weights

Both final selected Kaggle submissions and their model-weight / wheel datasets are published on Kaggle:

- **Efficiency Track submission (`rv2`, #82 / 6,213 — 0.940 pub / 0.92219 priv @ 478 s):**
  - Notebook: [`ohioboy/rsna-knee-multi-submit-rv2`](https://www.kaggle.com/code/ohioboy/rsna-knee-multi-submit-rv2)
  - Model weights: [`ohioboy/rsna-knee-rv2`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rv2)
  - Offline DICOM codec wheels: [`ohioboy/rsna-knee-wheels`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-wheels)
- **Raw-score ensemble submission (`ensac`, 9 CoAtNet-2 members — 0.944 pub / 0.927 priv):**
  - Notebook: [`ohioboy/rsna-knee-multi-submit-ensac`](https://www.kaggle.com/code/ohioboy/rsna-knee-multi-submit-ensac)
  - Additional model weights: [`rc2`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rc2), [`rc5`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rc5), [`rv3`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rv3), [`rv4`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rv4), [`rf1`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rf1), [`rf2`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rf2), [`rf3`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rf3), [`rh1`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-rh1)

## Repository layout

| Path | What it is |
|---|---|
| [`docs/JOURNEY.md`](docs/JOURNEY.md) | **Start here.** Chronological phase-by-phase write-up: what worked, what didn't, and lessons learned |
| [`docs/SUBMISSIONS.md`](docs/SUBMISSIONS.md) | All 51 submissions with public/private AUC and what changed in each |
| [`RESULTS.md`](RESULTS.md) | Complete lab notebook (Sep 9 – Oct 23): every experiment with val, gold-58, timing, and LB numbers |
| [`docs/WORKFLOW.md`](docs/WORKFLOW.md) | Working notes on Kaggle CLI setup and the sharded kernel push-and-run workflow |
| [`notes/2026-09-28-wnn-share-and-timing.md`](notes/2026-09-28-wnn-share-and-timing.md) | Deep dive on WNN compute/score share, model-size scaling, and scoring-box timing |
| [`scripts/train_raptor.py`](scripts/train_raptor.py) | CoAtNet-2 trainer used for the final efficiency entry (`rv2`) and ensemble members (`rc*`, `rf*`, `rh1`, `rs1`) |
| [`scripts/extract_raptor.py`](scripts/extract_raptor.py) | Feature extraction for CoAtNet-2 members to fit the companion WNN head |
| [`scripts/soup_raptor.py`](scripts/soup_raptor.py) | Weight-soup experiment across CoAtNet-2 seeds |
| [`scripts/train_local.py`](scripts/train_local.py) | Local GPU trainer for CNN teachers/students (`effb0`, `effv2s`, `convnext_t`, `resnet50`) with distillation & checkpointing |
| [`scripts/`](scripts) | Local tooling: `extract_local.py`, `head_local.py`, `assemble_oof.py`, `eval_labels.py`, `eval_member.py`, `compare_teachers.py`, `package_model.py`, `fetch_cache.py`, `bench_infer.py`, `eff_private_estimate.py`, `klog.py`, `kver.py` |
| [`kaggle/preprocess/`](kaggle/preprocess) | Sharded Kaggle DICOM → uint8 volume cache builders (`preprocess.py` for v1–v4, `preprocess_v5.py` for v5) |
| [`kaggle/train/`](kaggle/train) | Pure pixel-level WNN trainer (`train_wnn.py`, NB / SGD tuple models, 2-layer DWN, 3D-CNN reference) |
| [`kaggle/feats/`](kaggle/feats) | Kaggle-side backbone fine-tuning (`finetune.py`), slice feature extraction (`extract_feats.py`), and WNN head training (`train_feat.py`) |
| [`kaggle/infer/`](kaggle/infer) | Submission notebooks (`infer_multi.py` final multi-GPU/CoAtNet/CNN runner, vendored `fastread_pub.py`, plus earlier `infer.py`, `infer_feat.py`, `infer_ens.py`) |
| [`relabel/`](relabel) | Radiology-report LLM relabelling criteria ([`CRITERIA.md`](relabel/CRITERIA.md)) and scripts (`glm_label.py`, `score_labeler.py`, `build_full_hybrid.py`, `check_full.py`) |
| [`cluster/`](cluster) | Slurm batch scripts and environment lockfile used on a local GPU cluster |
| [`kaggle-history/`](kaggle-history) | Post-competition Kaggle CLI exports: all 51 submissions and top-100 private efficiency LB |

## Approach in brief

1. **Preprocessing (`v5` cache & parity):** Each knee MRI study's DICOM series are decoded once into fixed-geometry
   `uint8` volumes. For the final efficiency entry (`rv2`), both training ([`kaggle/preprocess/preprocess_v5.py`](kaggle/preprocess/preprocess_v5.py))
   and Kaggle inference ([`kaggle/infer/infer_multi.py`](kaggle/infer/infer_multi.py)) use the same fast DICOM reader
   ([`kaggle/infer/fastread_pub.py`](kaggle/infer/fastread_pub.py)): 96 slices across 5 series slots (Sag FS/non-FS, Cor FS/non-FS, Ax),
   140 mm crop, per-series raw-code LUT normalisation.
2. **Weak supervision from reports:** Only 58 training studies carry radiologist labels; the remaining 4,349 have
   free-text radiology reports. Training progressed from a CC0 blend of public report-derived tables, through
   LLM relabelling ([`relabel/CRITERIA.md`](relabel/CRITERIA.md)) and multi-architecture teacher distillation, to
   `nartaa`'s `labels_v1_blend` table for the final CoAtNet-2 models.
3. **Dual CNN + weightless (WNN) head:** Every submitted model runs a single backbone pass over adjacent-slice triplets
   and feeds the pooled study features to both a linear/attention head (0.75 weight) and a 4-bit n-tuple lookup-table
   WNN head (20k neurons, 0.25 weight) at negligible extra runtime.
4. **Fast 2× T4 inference:** `infer_multi.py` runs one worker process per T4 GPU with bounded decode-ahead queues,
   per-series fast DICOM header/pixel parsing, and CUDA-friendly batching — scoring the ~1,532 hidden test studies in
   **478 s** (~8 min) end-to-end.

## Data, labels, and offline wheels (excluded from this repo)

Competition data, label tables, model weights, and binary wheels are intentionally excluded from this repository:

- **Competition data:** Download from [`rsna-knee-abnormality-detection`](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection)
  under RSNA competition rules. Extract the 58 gold-labelled studies to `data/labels/gold_58.csv` locally if reproducing
  offline evaluation.
- **Weak label tables:**
  - Early/hybrid experiments used the CC0 public report-derived tables by **stevenleehans** (v4) and **pilkwang** (v2),
    combined via `scripts/eval_labels.py`, plus LLM relabelling via `relabel/` + `scripts/qwen_label.py`.
  - Final CoAtNet-2 entries (`rc2`, `rv2`, `rv4`, `rf*`) used the public `labels_v1_blend` table by **nartaa**.
- **Offline DICOM codec wheels (for no-internet Kaggle submissions):** Published on Kaggle as
  [`ohioboy/rsna-knee-wheels`](https://www.kaggle.com/datasets/ohioboy/rsna-knee-wheels), or download directly for your
  Kaggle Python version (3.12 or 3.13):
  ```bash
  pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 312 \
      pylibjpeg pylibjpeg-libjpeg pylibjpeg-openjpeg python-gdcm -d data/wheels
  ```
- **Model weights & caches:** Trained weights for the final submissions are published as Kaggle datasets (linked above).
  Precomputed training caches (31–104 GB, derived from competition DICOMs) remain private per RSNA competition rules.

## Reproducing the final efficiency entry (`rv2`)

1. Build the `v5` uint8 training cache on Kaggle CPU shards (288 px, 96 slices):
   ```bash
   python kaggle/preprocess/build_and_push.py 5 --v5 --img 288
   ```
   Fetch and zstd-compress the shards locally with `scripts/fetch_cache.py`.
2. Train the CoAtNet-2 backbone (`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`) on a local GPU:
   ```bash
   python scripts/train_raptor.py --cache .work/cache5-288z \
       --weak data/labels/nartaa_labels_v1_blend.csv --gold data/labels/gold_58.csv \
       --holdgold --epochs 16 --out .work/runs/rv2
   ```
3. Extract study features and fit the 4-bit WNN head, then package into a Kaggle dataset:
   ```bash
   python scripts/extract_raptor.py .work/runs/rv2 .work/cache5-288z
   python scripts/head_local.py .work/runs/rv2
   python scripts/package_model.py .work/runs/rv2 rsna-knee-rv2
   ```
4. Push the Kaggle submission notebook (`kaggle/infer/build_and_push_multi.py`) pointing at the packaged model and
   `rsna-knee-wheels` datasets, verify on the 3-study public dry run, and submit.

## Credits & attribution

- **Public weak labels:** CC0 report-derived tables by **stevenleehans** (v4) and **pilkwang** (v2); `labels_v1_blend`
  by **nartaa**.
- **Vendored DICOM reader (`kaggle/infer/fastread_pub.py`):** Adapted verbatim from the public Kaggle notebook
  [*RSNA Knee 0945 Efficient 224crop*](https://www.kaggle.com/code/nartaa/rsna-knee-0945-efficient-224crop) by
  **nartaa** (Danial Zakaria), licensed under **Apache 2.0** (crediting **dreaddevelopment**'s Raptor pipeline).
- **Efficiency leaderboard data:** **ryanholbrook**'s `rsna-knee-abnormalities-efficiency-lb` notebook.
- **Competition data:** © RSNA (not redistributed in this repository).

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
