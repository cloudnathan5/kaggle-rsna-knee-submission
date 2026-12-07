#!/bin/bash
# RSNA training job on the LocalCluster (Slurm via Slinky). Preemptible: QOS `background` (priority 0; jobs in QOS
# `normal`, e.g. scripts/desktop-claim, preempt it) and requeued on preemption. scripts/train_local.py checkpoints on
# SIGTERM/SIGUSR1 to <run>/ckpt.pt and resumes from it, so a pause loses at most one optimizer step.
#   pause:  scontrol requeuehold <jobid>      resume:  scontrol release <jobid>      (or the LocalCluster AI dashboard)
#
# usage (Slurm login shell, as nathan; code and data synced by cluster/sync.sh):
#   sbatch -J <run> -p pro6000 --gres=shard:<N> -c 12 --mem=48G /models/rsna/code/cluster/job.sbatch <mode> <run> <train_local args...>
#   mode  teacher: train only (fold models; assembled by cluster/assemble_teacher.sh)
#         student: train, then features (scripts/extract_local.py) + WNN head (scripts/head_local.py, labels HEAD_WEAK)
#         raptor:  scripts/train_raptor.py (the public clean CoAtNet recipe: random window bags, attention MIL), train only
#SBATCH --account=people
#SBATCH --qos=background
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/models/rsna/logs/%x.out
set -euo pipefail
mode=$1 run=$2; shift 2
R=/models/rsna/runs/$run
cd /models/rsna/code
uv sync --frozen --quiet
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
export HF_HOME=/models/rsna/hf HF_HUB_OFFLINE=1   # timm backbones (coatnet2): pretrained weights pre-seeded by cluster/sync.sh, no downloads in jobs
echo "$(date '+%F %T') job $SLURM_JOB_ID ($mode $run) restart ${SLURM_RESTART_COUNT:-0} on $SLURMD_NODENAME, ${LC_GPU_MEM_GB:-?}GB GPU"

# On requeue/preemption Slurm sends SIGTERM to this shell only (then SIGKILLs the job KillWait = 30 s later, or after
# the QOS GraceTime on preemption), so forward it to the trainer and wait until it has written its checkpoint.
TRAINER=scripts/train_local.py; [ "$mode" = raptor ] && TRAINER=scripts/train_raptor.py
"$PY" $TRAINER "$@" --out "$R" & child=$!
trap 'kill -TERM $child 2>/dev/null' TERM; trap 'kill -USR1 $child 2>/dev/null' USR1
rc=0; wait $child || rc=$?
while kill -0 $child 2>/dev/null; do rc=0; wait $child || rc=$?; done
trap - TERM USR1
[ $rc = 3 ] && { echo "$(date '+%F %T') paused/preempted after a checkpoint"; exit 0; }    # INTERRUPTED: Slurm requeues it
[ $rc = 0 ] || exit $rc

if [ "$mode" = raptor ] && [ -f "$R/full.pt" ] && [ ! -f "$R/head/head.npz" ] && [ -z "${NO_HEAD:-}" ]; then
    cache=$(printf '%s\n' "$@" | grep -A1 -x -- --cache | tail -1)
    "$PY" scripts/extract_raptor.py "$R" "$cache"
    CUDA_VISIBLE_DEVICES= "$PY" scripts/head_local.py "$R"
fi
if [ "$mode" = student ] && [ ! -f "$R/head/head.npz" ]; then
    cache=$(printf '%s\n' "$@" | grep -A1 -x -- --cache | tail -1)
    "$PY" scripts/extract_local.py "$R" "$cache"
    CUDA_VISIBLE_DEVICES= "$PY" scripts/head_local.py "$R"
fi
echo "$(date '+%F %T') job $SLURM_JOB_ID done"
