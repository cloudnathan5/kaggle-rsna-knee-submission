"""Local equivalent of kaggle/feats/extract_feats.py for a scripts/train_local.py run: frozen per-slice features from the zstd cache.
Matches the Kaggle extractor and infer_multi.py exactly — fp16 eval backbone, slice_index() rule (rounded linspace over the span,
adjacent-slice triplets), 5 slots in order [0,2,4,1,3], ImageNet normalisation — so the WNN head trained on these features sees
the same inputs it will see at inference.
usage: .work/gpuenv/bin/python scripts/extract_local.py <run_dir> [cache_dir]
Writes <run_dir>/feats/{feats_<arch>ft.npy [n,5,DEPTH,C] float16, studies.csv, geometry.json}."""
import os, sys, json, time
import numpy as np, pandas as pd, zstandard as zstd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_local import make_backbone

run = sys.argv[1]; cache = sys.argv[2] if len(sys.argv) > 2 else ".work/cache3z"
g = json.load(open(os.path.join(run, "geometry.json"))); arch, DEPTH, SLOTS = g["arch"], int(g["depth"]), list(g["slots"])
idx = pd.read_csv(os.path.join(cache, "index.csv")); studies = idx.StudyInstanceUID.tolist()
shape = tuple(int(s) for s in idx["shape"].iloc[0].split("x")); DC, SIDE = shape[1], shape[-1]
zs = np.round(np.linspace(g["span_lo"] * (DC - 1), g["span_hi"] * (DC - 1), DEPTH)).astype(int)
zs = np.clip(np.stack([zs - 1, zs, zs + 1], 1), 0, DC - 1)                 # triplets, identical to extract_feats.slice_index

net = make_backbone(arch, img_size=SIDE); net.load_state_dict(torch.load(os.path.join(run, "backbone.pt"), map_location="cpu"), strict=True)
net = net.cuda().eval().half()
with torch.no_grad(): C = net(torch.zeros(1, 3, SIDE, SIDE, device="cuda", dtype=torch.half)).shape[-1]
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1).half(); std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1).half()
od = os.path.join(run, "feats"); os.makedirs(od, exist_ok=True)
out = np.lib.format.open_memmap(os.path.join(od, f"feats_{arch}ft.npy"), mode="w+", dtype=np.float16, shape=(len(studies), len(SLOTS), DEPTH, C))

def load(u): return np.frombuffer(zstd.ZstdDecompressor().decompress(open(os.path.join(cache, u + ".zst"), "rb").read()), np.uint8).reshape(shape)
from collections import deque
from concurrent.futures import ThreadPoolExecutor
t0 = time.time(); AHEAD = 32
# Bounded read-ahead: Executor.map submits every study at once and keeps each decompressed volume (~15 MB) until the GPU
# takes it -> ~69 GB for 4407 studies, OOM-killed under a Slurm job's memory limit (2026-10-07). 32 ahead = ~0.5 GB.
with torch.no_grad(), ThreadPoolExecutor(8) as ex:
    pending = deque(ex.submit(load, u) for u in studies[:AHEAD])
    for j in range(len(studies)):                                          # decompression overlaps GPU work
        v = pending.popleft().result()
        if j + AHEAD < len(studies): pending.append(ex.submit(load, studies[j + AHEAD]))
        x = torch.from_numpy(np.ascontiguousarray(v[SLOTS][:, zs])).cuda().reshape(-1, 3, SIDE, SIDE).half().div_(255)
        x = (x - mean) / std
        out[j] = net(x).reshape(len(SLOTS), DEPTH, C).float().cpu().numpy().astype(np.float16)
        if (j + 1) % 1000 == 0: print(f"{j+1}/{len(studies)} {time.time()-t0:.0f}s", flush=True)
out.flush(); pd.DataFrame({"StudyInstanceUID": studies}).to_csv(os.path.join(od, "studies.csv"), index=False)
json.dump(dict(depth=DEPTH, res=SIDE, cache_depth=DC, cache_side=SIDE, slots=SLOTS, backbone=f"{arch}ft", triplet=True,
               span_lo=g["span_lo"], span_hi=g["span_hi"]), open(os.path.join(od, "geometry.json"), "w"))
print(f"DONE {out.shape} in {time.time()-t0:.0f}s -> {od}", flush=True)
