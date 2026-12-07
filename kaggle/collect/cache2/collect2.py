"""Mount the three shard outputs and publish them as one private dataset via kagglehub (no local copy)."""
import os, glob, shutil, time, subprocess, sys
import numpy as np, pandas as pd, kagglehub
files = sorted(glob.glob("/kaggle/input/**/volumes_*.npy", recursive=True))
print("found:", files)
stage = "/kaggle/tmp/stage"; os.makedirs(stage, exist_ok=True)
for f in files:
    d = os.path.dirname(f)
    for g in glob.glob(d + "/*.csv") + [f]:
        dst = os.path.join(stage, os.path.basename(g))
        if not os.path.exists(dst): os.symlink(g, dst)
for f in files:
    v = np.load(f, mmap_mode="r"); print(os.path.basename(f), v.shape, f"{v.nbytes/1e9:.2f} GB", "nonzero-check", int(v[0].max()), int(v[-1].max()))
metas = pd.concat([pd.read_csv(g) for g in sorted(glob.glob(stage + "/meta_*.csv"))]); metas.to_csv(stage + "/meta_all.csv", index=False)
print("meta rows", len(metas), "present per slot", metas[metas.present == 1].groupby("slot").size().to_dict())
open(stage + "/README.md", "w").write("RSNA knee uint8 cache v2. volumes_k.npy [n,5,40,256,256] uint8 (resize 320, center crop 256); slots (Sag,FS)(Sag,nonFS)(Cor,FS)(Cor,nonFS)(Ax,FS); studies_k.csv row order; meta_all.csv provenance.\n")
# kagglehub follows symlinks? copy real files to be safe if disk allows, else upload from a dir of symlinks
print(subprocess.run("df -h /kaggle/tmp", shell=True, capture_output=True, text=True).stdout)
t = time.time()
kagglehub.dataset_upload("ohioboy/rsna-knee-cache2", stage, version_notes="uint8 5x40x256x256 cache (320 resize, 256 center crop), 4 shards")
print(f"UPLOAD DONE in {(time.time()-t)/60:.1f} min")
