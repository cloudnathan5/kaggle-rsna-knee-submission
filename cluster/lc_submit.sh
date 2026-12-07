#!/bin/bash
# Submit an RSNA job to the LocalCluster as nathan, from the desktop. The job scripts live on the worker's local disk
# (/models/rsna/code/cluster, synced by cluster/sync.sh), which the login pod can't see, so sbatch gets a two-line wrapper
# on stdin and the Slurm options on its command line. Prints the job id.
#   cluster/lc_submit.sh "<sbatch options>" <script under /models/rsna/code/cluster> [args...]
# e.g. cluster/lc_submit.sh "-J tn1_b0_f0 -p pro6000 --gres=shard:6 -c 12 --mem=48G" job.sbatch teacher tn1_b0_f0 --arch effb0 --fold 0 ...
set -euo pipefail
export KUBECONFIG=${KUBECONFIG:-$HOME/.kube/localcluster.yaml}
opts=$1 script=$2; shift 2
base="--parsable --account=people --qos=background --requeue --open-mode=append --output=/models/rsna/logs/%x.out"
printf '#!/bin/bash\nexec /models/rsna/code/cluster/%s %s\n' "$script" "$(printf '%q ' "$@")" |
    kubectl -n slurm exec -i deploy/slurm-login-login -- su nathan -s /bin/bash -c "sbatch $base $opts"
