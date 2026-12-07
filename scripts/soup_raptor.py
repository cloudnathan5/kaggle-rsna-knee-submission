"""Weight soup of scripts/train_raptor.py runs: average the float tensors of their full.pt (same arch, same pretrained init, same
recipe, different seeds / data splits) into ONE model — one model's inference cost. Writes <out>/{full,backbone,head}.pt and
geometry.json (from the first run; all must match), so cluster/job.sbatch mode `raptor` with NO_HEAD unset can then run
extract_raptor + head_local on it (train_raptor skips because full.pt exists), and package_model.py ships it like any run.
usage: python scripts/soup_raptor.py <out_dir> <run_dir> <run_dir> ..."""
import json, os, sys
import torch

out, runs = sys.argv[1], sys.argv[2:]
assert len(runs) >= 2, "need at least two runs"
geos = [json.load(open(os.path.join(r, "geometry.json"))) for r in runs]
for g in geos[1:]:
    assert g == geos[0], f"geometry differs: {g} vs {geos[0]}"
sds = [torch.load(os.path.join(r, "full.pt"), map_location="cpu") for r in runs]
avg = {k: (sum(sd[k].double() for sd in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
os.makedirs(out, exist_ok=True)
torch.save(avg, os.path.join(out, "full.pt"))
torch.save({k[3:]: v for k, v in avg.items() if k.startswith("bb.")}, os.path.join(out, "backbone.pt"))
torch.save({k[5:]: v for k, v in avg.items() if k.startswith("head.")}, os.path.join(out, "head.pt"))
json.dump(geos[0], open(os.path.join(out, "geometry.json"), "w"))
json.dump({"soup_of": [os.path.abspath(r) for r in runs]}, open(os.path.join(out, "results.json"), "w"), indent=1)
print(f"soup of {len(runs)} runs -> {out}: {len(avg)} tensors")
