"""Submission notebook: raw test DICOM -> same preprocessing as the cache -> WNN tuple lookups -> submission.csv.
No internet. Codec wheels come from the rsna-knee-wheels dataset; model.npz from the final training kernel output.
"""
import os, sys, glob, time, json, subprocess
import numpy as np, pandas as pd
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# ---------------------------------------------------------------- offline codec install (JPEG-Lossless / JPEG2000 series)
wheels = sorted(glob.glob("/kaggle/input/*/*/rsna-knee-wheels/*.whl") + glob.glob("/kaggle/input/rsna-knee-wheels/*.whl"))
if wheels:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps"] + wheels, capture_output=True, text=True)
    log("wheels installed" if r.returncode == 0 else f"wheel install failed: {r.stderr[-300:]}")
import cv2, pydicom
cv2.setNumThreads(1)
from multiprocessing import Pool

ROOT = os.environ.get("RSNA_ROOT") or next((d for d in glob.glob("/kaggle/input/*/rsna-knee-abnormality-detection") + ["/kaggle/input/rsna-knee-abnormality-detection", "/kaggle/input/competitions/rsna-knee-abnormality-detection"]
                                        if os.path.exists(os.path.join(d, "test.csv"))), "/kaggle/input/competitions/rsna-knee-abnormality-detection")   # Kaggle mounts either nested (competitions/...) or flat
MODEL = os.environ.get("RSNA_MODEL") or sorted(glob.glob("/kaggle/input/*/*/*/model.npz") + glob.glob("/kaggle/input/*/model.npz"))[0]
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
SLOTS6 = [("Sagittal", 1), ("Sagittal", 0), ("Coronal", 1), ("Coronal", 0), ("Axial", 1), ("Axial", 0)]
D, S = 32, 192          # cache geometry (must match preprocess.py)
NPROC = 4

z = np.load(MODEL); cfg = json.loads(str(z["config"])); mstruct = z["mstruct"]; table = z["table"].astype(np.float32); bias = z["bias"].astype(np.float32)
log("model", MODEL, "table", table.shape, "cfg", cfg)
thresholds = np.array(cfg["thresholds"], np.float32); TP = cfg["T"] + cfg["diffbits"]
SCALES = cfg["scales"] or [cfg["pool"]]; slots = cfg["slots"]; depth, size = cfg["depth"], cfg["size"]

# ---------------------------------------------------------------- preprocessing (verbatim from preprocess.py)
def read_series(sdir):
    files = sorted(glob.glob(os.path.join(sdir, "*.dcm")))
    slices, bad = [], 0
    for f in files:
        try:
            ds = pydicom.dcmread(f)
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0] if arr.shape[-1] in (3, 4) else arr[0]
            slope = float(getattr(ds, "RescaleSlope", 1) or 1); inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
            if slope != 1 or inter != 0: arr = arr * slope + inter
            iop = getattr(ds, "ImageOrientationPatient", None); ipp = getattr(ds, "ImagePositionPatient", None)
            pos = None
            if iop is not None and ipp is not None and len(iop) == 6 and len(ipp) == 3:
                r, c = np.array(iop[:3], float), np.array(iop[3:], float)
                pos = float(np.dot(np.array(ipp, float), np.cross(r, c)))
            inst = getattr(ds, "InstanceNumber", None)
            slices.append((pos, int(inst) if inst is not None else len(slices), arr))
        except Exception:
            bad += 1
    if not slices:
        raise RuntimeError(f"no readable slices in {sdir} ({bad} bad)")
    if all(s[0] is not None for s in slices): slices.sort(key=lambda s: (s[0], s[1]))
    else: slices.sort(key=lambda s: s[1])
    imgs = [cv2.resize(s[2], (S, S), interpolation=cv2.INTER_AREA) if s[2].shape != (S, S) else s[2] for s in slices]
    vol = np.stack(imgs).astype(np.float32)
    lo, hi = np.percentile(vol, [0.5, 99.5])
    if hi <= lo: hi = lo + 1
    vol = np.clip((vol - lo) / (hi - lo), 0, 1)
    n = vol.shape[0]
    idx = np.clip(np.round(np.linspace(0, n - 1, D)).astype(int), 0, n - 1)
    return (vol[idx] * 255).astype(np.uint8)

def study_volume(args):
    study, rows, split = args
    vols = np.zeros((6, D, S, S), np.uint8)
    for k, (plane, fs) in enumerate(SLOTS6):
        cands = [r for r in rows if r["Anatomical_Plane"] == plane and int(r["Fluid_Sensitive"]) == fs]
        counts = []
        for r in cands:
            sdir = os.path.join(ROOT, f"{split}_series", study, r["SeriesInstanceUID"])
            try: nf = len(os.listdir(sdir))
            except Exception: nf = 0
            counts.append((-nf, r["SeriesInstanceUID"], sdir))
        counts.sort()
        for _, suid, sdir in counts:
            try:
                vols[k] = read_series(sdir); break
            except Exception as e:
                print("series failed", study[-12:], suid[-12:], str(e)[:80], flush=True)
    return study, encode_study(vols)

# ---------------------------------------------------------------- encoding (verbatim from train_wnn.py)
def downsample(v, pool, depth, size):
    Dd, Ss = v.shape[1], v.shape[2]
    zs = np.linspace(0, Dd - 1, depth).round().astype(int)
    v = v[:, zs].astype(np.float32)
    if pool > 1:
        m = (Ss // pool) * pool
        v = v[:, :, :m, :m].reshape(v.shape[0], depth, m // pool, pool, m // pool, pool).mean(axis=(3, 5))
    S2 = v.shape[-1]; o = (S2 - size) // 2
    return v[:, :, o:o + size, o:o + size]

def diff_planes(v, n):
    k, Dd, Ss, _ = v.shape
    outs = []
    offs = [(0, 0, 1), (0, 1, 0), (0, 0, 2), (0, 2, 0), (1, 0, 0), (0, 1, 1)][:n]
    for dz, dy, dx in offs:
        sh = np.zeros_like(v)
        sh[:, :Dd - dz, :Ss - dy, :Ss - dx] = v[:, dz:, dy:, dx:]
        outs.append(v > sh + 2.0)
    return np.stack(outs, -1)

def encode_study(vol6):
    outs = []
    for pf in SCALES:
        v = downsample(vol6[slots], pf, depth, size)
        bits = v[..., None] >= thresholds
        if cfg["diffbits"]: bits = np.concatenate([bits, diff_planes(v, cfg["diffbits"])], -1)
        outs.append(bits.reshape(-1))
    return np.packbits(np.concatenate(outs))

def materialize(m, depth, S_big, T, pad, dy, dx):
    return (((m[..., 0] * depth + m[..., 1]) * S_big + (m[..., 2] + pad + dy)) * S_big + (m[..., 3] + pad + dx)) * T + m[..., 4]

flat_idx = materialize(mstruct, depth, size, TP, 0, 0, 0)
byte_idx = flat_idx >> 3; bit_sh = (7 - (flat_idx & 7)).astype(np.uint8)
n = mstruct.shape[1]; weights = (1 << np.arange(n)[::-1]).astype(np.int64); N = mstruct.shape[0]

def predict(packed):
    bits = (packed[byte_idx] >> bit_sh) & 1                     # N, n
    addr = (bits.astype(np.int64) * weights).sum(-1)            # N
    return 1 / (1 + np.exp(-(table[np.arange(N), addr].mean(0) + bias)))

# ---------------------------------------------------------------- run
split = "test"
test = pd.read_csv(os.path.join(ROOT, "test.csv")); ts = pd.read_csv(os.path.join(ROOT, "test_series.csv"))
groups = {s: g.to_dict("records") for s, g in ts.groupby("StudyInstanceUID")}
studies = test["StudyInstanceUID"].tolist()
log(f"{len(studies)} test studies")
preds = {}
with Pool(NPROC) as pool:
    for i, (study, packed) in enumerate(pool.imap_unordered(study_volume, [(s, groups.get(s, []), split) for s in studies], chunksize=1), 1):
        preds[study] = predict(packed)
        if i % 100 == 0 or i == len(studies): log(f"{i}/{len(studies)}")
sub = pd.DataFrame([[s] + list(preds.get(s, np.full(12, 0.5))) for s in studies], columns=["StudyInstanceUID"] + LABELS)
sub.to_csv("submission.csv", index=False)
log("wrote submission.csv", sub.shape); print(sub.head(3).to_string())
