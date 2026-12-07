# Handoff note — WNN share, model size, and scoring-box timing (2026-09-28)

This note covers one discussion session plus one Kaggle timing run. The measured numbers are also logged in `RESULTS.md` (section "Scoring-box timing") and in the project memory.

## 1. How much of the best submission is WNN?

Best efficiency pick: **stx** (submission 56619819, public LB **0.922**). It has 2 EfficientNet-B0 members. Each member does one backbone pass and feeds the pooled 12,800-d features to two heads:

```
MRI slices → EffB0 backbone → 12,800 features ─┬→ linear (CNN) head × 0.75 ─┐
                                               └→ WNN lookup head   × 0.25 ─┴→ blended prediction
```

| | Neural | WNN |
|---|---|---|
| Compute per study (2 members) | ~160 GFLOPs (80 images × 2 × 1.0 GFLOP @256 px) | ~0.35M compares/lookups (~0.0002%) |
| Stored numbers per member | 4.0M backbone + 0.15M linear head | 3.84M table entries (20k neurons × 16 addr × 12, fp16, 7.7 MB) |
| Share of the vote | 75% | 25% |
| Score contribution | essentially all | ~+0.001–0.002 (OOF sweep: 0.8813 at 75/25 vs 0.8800 CNN-only) |

- 0.922 is a **hybrid**, not CNN-only. Our best CNN-only submission was cnn4 (0.917, older backbones). A CNN-only stx was never submitted (hybrids-only policy); it would probably score ~0.920–0.921.
- Changing the vote split frees **no compute**: both heads always run on the same backbone features, and both are ~free.
- The WNN head is a classifier on CNN features. During fine-tuning the backbone was trained through the linear head, so the features are already linearly separable. The WNN re-learns that mapping with 25× more parameters than the linear head.

## 2. Every WNN-heavy design we tried

| Design | WNN share | Public LB |
|---|---|---|
| Pixel WNN (thermometer pixels → tuple tables, no CNN) | 100%, multiplier-free, CPU | 0.698 → **0.732** |
| Frozen ImageNet ResNet18 features → WNN head | all task learning in the WNN | 0.756 → **0.778** (≈ logistic regression) |
| Fine-tuned CNN → WNN head only (all6) | final decision 100% WNN | **0.907** (vs 0.916 CNN heads, same backbones) |
| WNN (LUT) head trained jointly with the backbone | — | failed: 0.763 val vs 0.869, never submitted |
| Dual head, 25% WNN (current) | 25% vote | **0.922** |

- **Pixel WNN:** had to shrink slices to 64 px. A 3D CNN at the same 64 px reached 0.765 val vs 0.739 for the WNN, so most of its deficit comes from the tiny input. Its tables are 50k × 256 × 12 = **153.6M entries**, about 38× the B0 backbone: WNNs trade arithmetic for memory.
- **Why WNNs make poor feature extractors:**
  - No weight sharing across positions: a shifted tear hits different neurons.
  - No depth: a 2-layer DWN was no better than 1 layer, and lookups pass almost no gradient.
  - Table cells only "count" exact bit patterns, which works for meaningful feature bits, not raw MRI intensities.
  - They suit classifying good binary features, or small aligned inputs (MNIST, low-dim sensor signals).
- **ASIC angle:** the 4M-param B0 is easy to run on an off-the-shelf edge NPU (~4 MB int8, ~80 GMACs/study). The WNN head adds nothing to that. Only a fully weightless model is multiplier-free, and that one scores 0.73.

## 3. Model size is not our limit (measured)

| Change | Result |
|---|---|
| ResNet18 → ResNet34 | no gain |
| EffB0 → EffNetV2-S (single model) | +0.006 val (CI barely > 0); fits train labels much better → labels are the ceiling |
| EffB0 → ConvNeXt-T | +0.002 |
| 384 px vs 256 px | no gain, 2.25× slower |
| **3 different architectures (B0 + V2-S + ConvNeXt)** | **+0.012 val**, the biggest offline gain |

- **A 1B-param model:** weak labels (~0.89 vs gold) and 4,407 studies limit it. Full fine-tuning with Adam won't fit a T4. At ~500–700× B0's FLOPs per image it would probably add ~30 min–2 h of inference, and it cannot pay off on the efficiency track.
- **Public notebook `pjmathematician/rsna-knee-d4-lite`:** 0.945 public, claims "<30 min" on 2×T4 (unverified; its saved run only processed 3 test studies).
  - Main backbone: `coatnet_rmlp_2_rw_384` (72.9M params, 42.8 GMACs/img; 18× our params, ~85× our per-image compute), ~13 checkpoints.
  - Also: 20 DINOv2-S tails, a 5-fold A5 branch, and RadImageNet ResNet50 heads. ~1B params total.
  - Its gains come from architecture diversity. If its runtime is real, it and its forks beat us on efficiency (0.023 AUC ≈ 27 min).

## 4. Scoring-box timing (the key new finding)

Kernel `ohioboy/rsna-knee-timing-t4x2`:
- **Setup:** real `infer_multi.py` decoder, stx pair + hyb2x pair; V2-S/ConvNeXt random-init (speed only). Each config uses its own cold random subset of 120 train studies with 4 decode workers.
- **Box:** **2× Tesla T4** (we only ever used `cuda:0`) + 4 vCPU (2 physical cores).

| Pure GPU per member (fp16, 80 images) | ms/study | min / 1532 studies |
|---|---|---|
| EffB0 | 73.8 | 1.9 |
| EffNetV2-S @256 | 148.8 | 3.8 |
| ConvNeXt-T @256 | 120.8 | 3.1 |

| End-to-end config | min / 1532 | GPU loop idle, waiting on decode |
|---|---|---|
| decode only | 21.1 | 100% |
| stx (2× B0), 1 GPU | 21.7 (repeat: 20.2) | ~80% |
| 4× B0, 1 GPU | 22.4 | 62% |
| stx + V2-S, 1 / 2 GPUs | 22.8 / 20.8 | ~64% |
| stx + ConvNeXt, 1 / 2 GPUs | 21.5 / 23.8 | ~63% |

**Conclusions:**
- **Inference is DICOM-decode-bound** (~0.8 s/study). Every config is within noise (~±7%) of decode-only. Members hide behind decoding until they need ~0.8 s/study, about 10 B0-equivalents.
- **The old additive cost model was wrong.** It charged ~2 min per extra member and 3.8 min for flip TTA; the real cost is unmeasurably small. hyb4fx (0.922) and hyb2xf (0.921) were **not** slower than stx, so the earlier "loses on efficiency" calls were wrong.
- Our scored runtime is probably **~20–22 min**, not ~15. The old timing run used the first 60 sorted studies, not a random sample.
- The second GPU doesn't help while decode-bound.
- **Decode speed is now the runtime lever:** halving decode (~10 min) would be worth ~0.009 AUC.

## 5. Open next steps (none started; each needs the user's go-ahead)

1. **Cheapest LB test, existing models only:** stx pair + hyb2x pair + flip TTA, e.g. `build_and_push_multi.py <sfx> --flip both:rsna-knee-ft-eb0sx2:rsna-knee-fhead-eb0sx2fin:0.75:0.25 both:rsna-knee-ft-eb0sx3:... both:rsna-knee-ft-eb0x2:... both:rsna-knee-ft-eb0x3:...`. It should run at stx's speed. It's an ensemble, not a new student, so ask before submitting.
2. **Architecture diversity in the student ensemble:**
   - Train `--final` V2-S / ConvNeXt-T students with the stx recipe (desktop ~30 min/run when the GPU is free).
   - Add `efficientnet_v2_s` / `convnext_tiny` to the arch dict in `kaggle/infer/infer_multi.py`, which currently supports only resnet*/effb0.
3. **Faster decoding:**
   - Profile `read_series`: pydicom decode, float conversion, two resize geometries, percentile.
   - Consider decoding only the slices actually sampled, or a single geometry.
   - Any change must stay byte-identical to training preprocessing (see the `rsna-knee-verify-*` kernels).
4. **2-GPU split:** only matters once member compute exceeds decode time.

## Files

- **Timing harness:** `kaggle/infer/timing_multi.py`
- **Builder:** `kaggle/infer/build_and_push_timing.py` (`--local` + `RSNA_LOCAL=.work/pkg TIMING_FAKE=1` for a CPU smoke test)
- **Push/wait/fetch script:** `.work/runs/push_timing.sh`
- **Raw output:** `.work/timing-t4x2/timing.json`, `.work/timing-t4x2/rsna-knee-timing-t4x2.log`
- **Rerun:**
  ```
  .venv/bin/python kaggle/infer/build_and_push_timing.py <sfx> <4 × both:ft:head:0.75:0.25>
  ```
  Kaggle refuses the push while 2 GPU sessions are busy; retry.
