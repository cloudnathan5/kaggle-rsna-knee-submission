#!/bin/bash
# CPU job: assemble a teacher's out-of-fold predictions from its fold runs (scripts/assemble_oof.py per architecture,
# then the logit mean over architectures, as queue_t2.sh did) -> /models/rsna/runs/oof_<name>.npz
#   sbatch -J <name>-assemble -c 4 --mem=16G --dependency=afterok:<fold jobs> cluster/assemble_teacher.sh <name> <arch>...
#SBATCH --account=people
#SBATCH --qos=background
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/models/rsna/logs/%x.out
set -euo pipefail
name=$1; shift
cd /models/rsna/code; uv sync --frozen --quiet; PY="$UV_PROJECT_ENVIRONMENT/bin/python"; R=/models/rsna/runs
for a in "$@"; do CUDA_VISIBLE_DEVICES= "$PY" scripts/assemble_oof.py "$R/oof_${name}_$a.npz" $(for f in 0 1 2 3 4; do echo "$R/${name}_${a}_f$f"; done); done
CUDA_VISIBLE_DEVICES= "$PY" - "$R" "$name" "$@" <<'PY'
import sys, numpy as np
R, name, archs = sys.argv[1], sys.argv[2], sys.argv[3:]
zs = [np.load(f"{R}/oof_{name}_{a}.npz") for a in archs]
assert all((z["studies"] == zs[0]["studies"]).all() for z in zs)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
E = np.mean([lg(z["P"]) for z in zs], 0)
np.savez(f"{R}/oof_{name}.npz", studies=zs[0]["studies"], P=(1 / (1 + np.exp(-E))).astype(np.float32))
print(f"wrote {R}/oof_{name}.npz from {archs}")
PY
