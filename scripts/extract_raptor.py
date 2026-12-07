"""Frozen window-bag features of a scripts/train_raptor.py run, for the WNN head (scripts/head_local.py), matching
kaggle/infer/infer_multi.py's raptor path exactly: fp16 eval backbone, raptor_windows() rule (k_eval evenly spaced valid centres),
central crop + resize + norm via train_raptor.prep (fp16, as at inference). Features are stored as [n, 1, K, C] so train_feat's 'meanmax' pooling gives the same 2C vector
(mean and max over the bag) that infer_multi pools.
usage: .work/gpuenv/bin/python scripts/extract_raptor.py <run_dir> <cache_dir>"""
import os, sys, json, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, zstandard as zstd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_local import make_backbone
from train_raptor import centres, pick_eval, prep

run, cache = sys.argv[1], sys.argv[2]
g = json.load(open(os.path.join(run, "geometry.json"))); arch, K, RES, SLOTS = g["arch"], int(g["k_eval"]), int(g["res"]), list(g["slots"])
idx = pd.read_csv(os.path.join(cache, "index.csv")); studies = idx.StudyInstanceUID.tolist()
shape = tuple(int(s) for s in idx["shape"].iloc[0].split("x")); DC = shape[1]
net = make_backbone(arch, img_size=RES); net.load_state_dict(torch.load(os.path.join(run, "backbone.pt"), map_location="cpu"), strict=True)
net = net.cuda().eval().half()
with torch.no_grad(): C = net(torch.zeros(1, 3, RES, RES, device="cuda", dtype=torch.half)).shape[-1]
od = os.path.join(run, "feats"); os.makedirs(od, exist_ok=True)
out = np.lib.format.open_memmap(os.path.join(od, f"feats_{arch}ft.npy"), mode="w+", dtype=np.float16, shape=(len(studies), 1, K, C))

def load(u):
    v = np.frombuffer(zstd.ZstdDecompressor().decompress(open(os.path.join(cache, u + ".zst"), "rb").read()), np.uint8).reshape(shape)[SLOTS]   # geometry slots: [0,2,4,1,3] or [0] (v5)
    sel = pick_eval(centres(v, DC) or [(0, 1)], K); sel = sel + [sel[-1]] * (K - len(sel))
    return np.stack([v[s, c - 1:c + 2] for s, c in sel])

t0 = time.time(); AHEAD = 32
with torch.no_grad(), ThreadPoolExecutor(8) as ex:
    pending = deque(ex.submit(load, u) for u in studies[:AHEAD])
    for j in range(len(studies)):
        x = pending.popleft().result()
        if j + AHEAD < len(studies): pending.append(ex.submit(load, studies[j + AHEAD]))
        x = prep(torch.from_numpy(x).cuda().half(), RES, float(g.get("crop", 1.0)), g.get("norm", "none"))
        out[j, 0] = net(x).float().cpu().numpy().astype(np.float16)
        if (j + 1) % 1000 == 0: print(f"{j+1}/{len(studies)} {time.time()-t0:.0f}s", flush=True)
out.flush(); pd.DataFrame({"StudyInstanceUID": studies}).to_csv(os.path.join(od, "studies.csv"), index=False)
json.dump(dict(g, backbone=f"{arch}ft", depth=K), open(os.path.join(od, "geometry.json"), "w"))
print(f"DONE {out.shape} in {time.time()-t0:.0f}s -> {od}", flush=True)
