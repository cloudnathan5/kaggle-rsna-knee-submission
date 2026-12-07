#!/bin/bash
# Build/refresh the job Python environment on a node and print what it sees (no GPU work).
set -euo pipefail
cd /models/rsna/code; uv sync --frozen --quiet; PY="$UV_PROJECT_ENVIRONMENT/bin/python"
echo "node $SLURMD_NODENAME, env $UV_PROJECT_ENVIRONMENT, GPU mem cap ${LC_GPU_MEM_GB:-none}"
"$PY" -c "import torch, torchvision, sklearn, zstandard; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
ls /models/rsna/data; ls /models/rsna/data/cache3z | wc -l
