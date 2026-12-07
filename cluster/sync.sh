#!/bin/bash
# Mirror what cluster jobs need into the desktop's /models (= /var/lib/localcluster/models, local disk, seen by jobs on
# pro6000-0 as /models): code (scripts/, the two WNN-head sources, cluster/), label tables, teacher OOF files, and the
# caches as hard links (same filesystem, no extra space). Re-run after changing any script.
set -euo pipefail
cd "$(dirname "$0")/.."
R=${RSNA_MODELS:-/var/lib/localcluster/models/rsna}
mkdir -p "$R"/code/{scripts,cluster,kaggle/train,kaggle/feats,data/labels} "$R"/data/labels "$R"/runs "$R"/logs
chmod 1777 "$R"/runs "$R"/logs
cp scripts/{train_local,train_raptor,extract_local,extract_raptor,head_local,assemble_oof}.py "$R"/code/scripts/
cp -p cluster/*.sh cluster/*.sbatch "$R"/code/cluster/
cp cluster/pyproject.toml cluster/uv.lock "$R"/code/   # jobs run `uv sync --frozen` (they can't write here)
cp kaggle/train/train_wnn.py "$R"/code/kaggle/train/; cp kaggle/feats/train_feat.py "$R"/code/kaggle/feats/
cp data/labels/*.csv "$R"/code/data/labels/; cp data/labels/*.csv "$R"/data/labels/
for c in cache2z cache2altz cache3z cache3altz cache5-288z; do [ -d "$R/data/$c" ] || [ ! -d ".work/$c" ] || cp -al ".work/$c" "$R/data/$c"; done
mkdir -p "$R"/hf/hub; for m in coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k; do cp -rnL ~/.cache/huggingface/hub/models--timm--$m "$R"/hf/hub/ 2>/dev/null || true; done   # timm pretrained weights (jobs run offline)
echo "synced to $R"
