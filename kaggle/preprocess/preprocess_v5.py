# v5 cache (2026-10-10): the public 0.945 notebook's study reader (fastread_pub.make_builder("study_lut"), vendored in
# kaggle/infer/fastread_pub.py and prepended to this file by build_and_push.py --v5) applied to every train study:
# 96 slices = Sagittal FS 26 / Sagittal non-FS 22 / Coronal FS 18 / Coronal non-FS 12 / Axial any 18, 2-98% of each series by
# position, 140 mm crop, 2/98 percentile from raw codes, uint8, IMG px. Stored as [n, 1, 96, IMG, IMG] (one 96-slice "slot"),
# so train_raptor's window rule over a single slot == their window rule over the stacked volume.
import os, sys, time, glob, subprocess
SHARD = __SHARD__; NSHARDS = __NSHARDS__; LIMIT = __LIMIT__; IMG = __IMG__
NPROC = 4
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "python-gdcm"], check=False)
import numpy as np, pandas as pd, cv2
cv2.setNumThreads(1)
from multiprocessing import Pool
SLOTS5 = [("Sagittal", 1, 26), ("Sagittal", 0, 22), ("Coronal", 1, 18), ("Coronal", 0, 12), ("Axial", -1, 18)]
MAXS = sum(s[2] for s in SLOTS5)
ROOT = next(d for d in glob.glob("/kaggle/input/*/rsna-knee-abnormality-detection") + ["/kaggle/input/rsna-knee-abnormality-detection", "/kaggle/input/competitions/rsna-knee-abnormality-detection"]
            if os.path.exists(os.path.join(d, "train_series.csv")))
TSDIR = os.path.join(ROOT, "train_series"); OUT = "/kaggle/working"
_SER = None; _READER = None
def _init(ser):
    global _SER, _READER
    _SER = ser; _READER = make_builder("study_lut", IMG, SLOTS5, hdr_threads=32, px_threads=16)
def _one(sid):
    t0 = time.time()
    try: vol, mask = _READER(sid, _SER, TSDIR); err = ""
    except Exception as e: vol = np.zeros((MAXS, IMG, IMG), np.uint8); mask = np.zeros(MAXS, np.uint8); err = f"{type(e).__name__}: {e}"[:200]
    return sid, vol, int(mask.sum()), err, time.time() - t0
def main():
    ts = pd.read_csv(os.path.join(ROOT, "train_series.csv")); ts["StudyInstanceUID"] = ts["StudyInstanceUID"].astype(str)
    studies = sorted(ts["StudyInstanceUID"].unique()); mine = [s for i, s in enumerate(studies) if i % NSHARDS == SHARD]
    if LIMIT: mine = mine[:LIMIT]
    ser = {s: g.to_dict("records") for s, g in ts[ts.StudyInstanceUID.isin(mine)].groupby("StudyInstanceUID")}
    print(f"v5 shard {SHARD}/{NSHARDS}: {len(mine)} studies, IMG {IMG}, root {ROOT}", flush=True)
    out = np.lib.format.open_memmap(os.path.join(OUT, f"volumes_{SHARD}.npy"), mode="w+", dtype=np.uint8, shape=(len(mine), 1, MAXS, IMG, IMG))
    pd.DataFrame({"StudyInstanceUID": mine}).to_csv(os.path.join(OUT, f"studies_{SHARD}.csv"), index=False)
    order = {s: i for i, s in enumerate(mine)}; meta = []; t0 = time.time()
    with Pool(NPROC, initializer=_init, initargs=(ser,)) as pool:
        for n, (sid, vol, nvalid, err, dt) in enumerate(pool.imap_unordered(_one, mine, chunksize=1), 1):
            out[order[sid], 0] = vol; meta.append(dict(StudyInstanceUID=sid, valid=nvalid, err=err, sec=round(dt, 2)))
            if n % 50 == 0 or n == len(mine):
                el = time.time() - t0
                print(f"{n}/{len(mine)} {el/60:.1f} min  {el/n:.3f} s/study wall ({NPROC} procs)  eta {(len(mine)-n)*el/n/60:.1f} min", flush=True)
    out.flush(); m = pd.DataFrame(meta); m.to_csv(os.path.join(OUT, f"meta_{SHARD}.csv"), index=False)
    print("valid slices: mean", round(m.valid.mean(), 1), "min", m.valid.min(), "| errors", int((m.err != "").sum()), m[m.err != ""].err.head(5).tolist())
    print(f"DONE shard {SHARD} in {(time.time()-t0)/60:.1f} min", flush=True)
if __name__ == "__main__":
    main()
