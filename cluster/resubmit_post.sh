#!/bin/bash
# Re-run only the post-training steps (features + WNN head) of finished students: job.sbatch in student mode skips training
# when <run>/preds.npz exists. Small footprint (2 shards, 4 CPUs, 24 GB; a B0 head peaked at 16.2 GB, R50 features are 1.6x larger -> give it 32 GB) so it fits next to a training job.
# usage: cluster/resubmit_post.sh sn_b0_v2 sn_cnxt_v3 ...   (2026-10-07: after the extract_local read-ahead OOM)
set -euo pipefail
cd "$(dirname "$0")/.."
D=/models/rsna/data; NEW=$D/labels/weak_labels_hybrid_full.csv
declare -A ARCH=([b0]=effb0 [cnxt]=convnext_t [v2s]=effv2s [r50]=resnet50)
SA="--final --epochs 16 --batch 8 --workers 12 --weak $NEW --gold $D/labels/gold_58.csv --teacher /models/rsna/runs/oof_tn1.npz --alpha 0.5 --alt_p 0.5"
for run in "$@"; do
  t=${run#sn_}; tag=${t%_v*}; g=${run##*_v}
  id=$(cluster/lc_submit.sh "-J ${run}_post -p pro6000 --gres=shard:2 -c 4 --mem=24G --export=ALL,HEAD_WEAK=$NEW" \
       job.sbatch student $run --arch ${ARCH[$tag]} $SA --cache $D/cache${g}z --alt_cache $D/cache${g}altz)
  echo "${run}_post $id" | tee -a .work/runs/relabel_jobs.txt
done
