#!/bin/bash
# Full-relabel retrain on the LocalCluster (2026-10-06), all preemptible (QOS background):
#   teacher tn1 = round-1 teacher recipe on data/labels/weak_labels_hybrid_full.csv (no distillation): B0 / V2-S / ConvNeXt-T
#                 x 5 folds, 8 epochs, cache v3 -> assembled to /models/rsna/runs/oof_tn1.npz (logit mean over archs)
#   students sn_* = the mix8 recipe (16 ep, --final, hybrid_full labels, teacher tn1 alpha .5, alt_p .5) for B0, ConvNeXt-T,
#                 EffNetV2-S, ResNet-50 x {v2, v3} caches, then features + WNN head (HEAD_WEAK = hybrid_full)
# Job ids -> .work/runs/relabel_jobs.txt. tn1_b0_f0 (job 99) was submitted by hand as the pause/resume test.
set -euo pipefail
cd "$(dirname "$0")/.."
S=cluster/lc_submit.sh; D=/models/rsna/data; OUT=.work/runs/relabel_jobs.txt
NEW=$D/labels/weak_labels_hybrid_full.csv
TA="--epochs 8 --batch 8 --workers 12 --cache $D/cache3z --weak $NEW --gold $D/labels/gold_58.csv"
declare -A SHARDS=([effb0]=6 [effv2s]=9 [convnext_t]=7 [resnet50]=6)
declare -A TAG=([effb0]=b0 [effv2s]=v2s [convnext_t]=cnxt [resnet50]=r50)
teacher_ids=(${TEACHER_IDS:-99})
for arch in effb0 effv2s convnext_t; do
  for f in 0 1 2 3 4; do
    run=tn1_${TAG[$arch]}_f$f; [ $run = tn1_b0_f0 ] && continue
    id=$($S "-J $run -p pro6000 --gres=shard:${SHARDS[$arch]} -c 8 --mem=40G" job.sbatch teacher $run --arch $arch --fold $f $TA)
    teacher_ids+=($id); echo "$run $id" | tee -a $OUT
  done
done
dep=$(IFS=:; echo "${teacher_ids[*]}")
asm=$($S "-J tn1_assemble -p pro6000 -c 4 --mem=16G --dependency=afterok:$dep" assemble_teacher.sh tn1 b0 v2s cnxt)
echo "tn1_assemble $asm" | tee -a $OUT
SA="--final --epochs 16 --batch 8 --workers 12 --weak $NEW --gold $D/labels/gold_58.csv --teacher /models/rsna/runs/oof_tn1.npz --alpha 0.5 --alt_p 0.5"
for arch in effb0 convnext_t effv2s resnet50; do
  for g in 2 3; do
    run=sn_${TAG[$arch]}_v$g
    id=$($S "-J $run -p pro6000 --gres=shard:${SHARDS[$arch]} -c 8 --mem=40G --dependency=afterok:$asm --export=ALL,HEAD_WEAK=$NEW" \
         job.sbatch student $run --arch $arch $SA --cache $D/cache${g}z --alt_cache $D/cache${g}altz)
    echo "$run $id" | tee -a $OUT
  done
done
