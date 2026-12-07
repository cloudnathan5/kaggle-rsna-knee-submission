"""Ensemble submission (hybrid feature head + pixel WNN, logit-weighted): raw test DICOM -> cache-equivalent volumes -> frozen ImageNet backbone features -> WNN tuple head -> submission.csv.
No internet. Inputs: rsna-knee-wheels (codecs), feats kernel output (<backbone>_imagenet.pt), head kernel output (head.npz).
"""
import os, sys, glob, time, json, subprocess
import numpy as np, pandas as pd
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

wheels = sorted(glob.glob("/kaggle/input/*/*/rsna-knee-wheels/*.whl") + glob.glob("/kaggle/input/rsna-knee-wheels/*.whl"))
if wheels:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps"] + wheels, capture_output=True, text=True)
    log("wheels installed" if r.returncode == 0 else f"wheel install failed: {r.stderr[-300:]}")
import cv2, pydicom, torch, torchvision
cv2.setNumThreads(1)
from multiprocessing import Pool

ROOT = os.environ.get("RSNA_ROOT") or next((d for d in glob.glob("/kaggle/input/*/rsna-knee-abnormality-detection") + ["/kaggle/input/rsna-knee-abnormality-detection", "/kaggle/input/competitions/rsna-knee-abnormality-detection"]
                                        if os.path.exists(os.path.join(d, "test.csv"))), "/kaggle/input/competitions/rsna-knee-abnormality-detection")   # Kaggle mounts either nested (competitions/...) or flat
HEAD = os.environ.get("RSNA_HEAD") or sorted(glob.glob("/kaggle/input/*/*/*/head.npz") + glob.glob("/kaggle/input/*/head.npz"))[0]
MODEL = os.environ.get("RSNA_MODEL") or sorted(glob.glob("/kaggle/input/*/*/*/model.npz") + glob.glob("/kaggle/input/*/model.npz"))[0]
WEIGHTS = os.environ.get("RSNA_WEIGHTS") or sorted(glob.glob("/kaggle/input/*/*/*/*_imagenet.pt") + glob.glob("/kaggle/input/*/*_imagenet.pt"))[0]
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
SLOTS6 = [("Sagittal", 1), ("Sagittal", 0), ("Coronal", 1), ("Coronal", 0), ("Axial", 1), ("Axial", 0)]   # truncated to NSLOT at use
NPROC = 4; SLOTS = [0, 2, 4, 1, 3]; BATCH = 80
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- head
z = np.load(HEAD); cfg = json.loads(str(z["config"])); qs = z["qs"]; mapping = z["mapping"]; table = z["table"].astype(np.float32); bias = z["bias"].astype(np.float32)
N, n = mapping.shape; weights = (1 << np.arange(n)[::-1]).astype(np.int64); T = cfg["T"]; DEPTH = int(cfg.get("depth", 16))
GEO = cfg.get("geometry") or {}
RES = int(GEO.get("res", 224)); D = int(GEO.get("cache_depth", 32)); S = int(GEO.get("cache_side", 192))
RESIZE, CROP = (320, 256) if S == 256 else (S, 0)          # v2 cache: resize 320 then center-crop 256; v1: resize 192
NSLOT = 5 if S == 256 else 6
log("head", HEAD, cfg, "weights", WEIGHTS, "device", dev)

# ---------------------------------------------------------------- backbone
bb = os.path.basename(WEIGHTS).split("_")[0]
if bb in ("resnet18", "resnet18ft"): net = torchvision.models.resnet18(weights=None)
elif bb in ("resnet34", "resnet34ft"): net = torchvision.models.resnet34(weights=None)
elif bb in ("resnet50", "radr50"): net = torchvision.models.resnet50(weights=None)
elif bb in ("effb0", "effb0ft"): net = torchvision.models.efficientnet_b0(weights=None)
sd = torch.load(WEIGHTS, map_location="cpu")
if hasattr(net, "fc"): net.fc = torch.nn.Identity()
else: net.classifier = torch.nn.Identity()
sd = {k: v for k, v in sd.items() if not k.startswith(("fc.", "classifier."))}   # checkpoints may or may not include the ImageNet classifier
net.load_state_dict(sd, strict=True)
net = net.to(dev).eval()
if dev == "cuda": net = net.half()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
if dev == "cuda": mean, std = mean.half(), std.half()
zs = np.linspace(0, D - 1, DEPTH).round().astype(int)

def features(vol6):
    """vol6 [6,32,192,192] uint8 -> [5,16,C] float32 (same ops as extract_feats.py)."""
    with torch.no_grad():
        x = torch.from_numpy(vol6[SLOTS][:, zs]).to(dev).reshape(-1, 1, S, S)
        x = (x.half() if dev == "cuda" else x.float()).div_(255)
        if S != RES: x = torch.nn.functional.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - mean) / std
        f = torch.cat([net(x[a:a + BATCH]) for a in range(0, x.shape[0], BATCH)])
        return f.float().reshape(len(SLOTS), DEPTH, -1).cpu().numpy()

def head_logit(f):
    if cfg["pool"] == "meanmaxstd": x = np.concatenate([f.mean(1), f.max(1), f.std(1)], -1).reshape(-1)
    elif cfg["pool"] == "meanmax": x = np.concatenate([f.mean(1), f.max(1)], -1).reshape(-1)
    else: x = f.mean(1).reshape(-1)
    bits = (x[:, None] > qs.T).reshape(-1)                                  # F*T, feature-major
    addr = (bits[mapping].astype(np.int64) * weights).sum(-1)               # N
    return table[np.arange(N), addr].mean(0) + bias   # logit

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
    imgs = [cv2.resize(s[2], (RESIZE, RESIZE), interpolation=cv2.INTER_AREA) if s[2].shape != (RESIZE, RESIZE) else s[2] for s in slices]
    vol = np.stack(imgs).astype(np.float32)
    if CROP:
        o = (RESIZE - CROP) // 2; vol = vol[:, o:o + CROP, o:o + CROP]
    lo, hi = np.percentile(vol, [0.5, 99.5])
    if hi <= lo: hi = lo + 1
    vol = np.clip((vol - lo) / (hi - lo), 0, 1)
    nn_ = vol.shape[0]
    idx = np.clip(np.round(np.linspace(0, nn_ - 1, D)).astype(int), 0, nn_ - 1)
    return (vol[idx] * 255).astype(np.uint8)

def study_volume(args):
    study, rows, split = args
    vols = np.zeros((NSLOT, D, S, S), np.uint8)
    for k, (plane, fs) in enumerate(SLOTS6[:NSLOT]):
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
    return study, vols


# ---------------------------------------------------------------- pixel WNN
zp = np.load(MODEL); pcfg = json.loads(str(zp["config"])); mstruct = zp["mstruct"]; ptable = zp["table"].astype(np.float32); pbias = zp["bias"].astype(np.float32)
log("pixel model", MODEL, "table", ptable.shape)
pthresholds = np.array(pcfg["thresholds"], np.float32); TP = pcfg["T"] + pcfg["diffbits"]
PSCALES = pcfg["scales"] or [pcfg["pool"]]; pslots = pcfg["slots"]; pdepth, psize = pcfg["depth"], pcfg["size"]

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

def encode_study_pixel(vol6):
    outs = []
    for pf in PSCALES:
        v = downsample(vol6[pslots], pf, pdepth, psize)
        bits = v[..., None] >= pthresholds
        if pcfg["diffbits"]: bits = np.concatenate([bits, diff_planes(v, pcfg["diffbits"])], -1)
        outs.append(bits.reshape(-1))
    return np.packbits(np.concatenate(outs))

def materialize(m, depth, S_big, T, pad, dy, dx):
    return (((m[..., 0] * depth + m[..., 1]) * S_big + (m[..., 2] + pad + dy)) * S_big + (m[..., 3] + pad + dx)) * T + m[..., 4]

flat_idx = materialize(mstruct, pdepth, psize, TP, 0, 0, 0)
byte_idx = flat_idx >> 3; bit_sh = (7 - (flat_idx & 7)).astype(np.uint8)
pn = mstruct.shape[1]; pweights = (1 << np.arange(pn)[::-1]).astype(np.int64); PN = mstruct.shape[0]

def predict_pixel_logit(packed):
    bits = (packed[byte_idx] >> bit_sh) & 1                     # N, n
    addr = (bits.astype(np.int64) * pweights).sum(-1)
    return ptable[np.arange(PN), addr].mean(0) + pbias


W_HYB = 0.7
# ---------------------------------------------------------------- run
if __name__ == "__main__":
    split = "test"
    test = pd.read_csv(os.path.join(ROOT, "test.csv")); ts = pd.read_csv(os.path.join(ROOT, "test_series.csv"))
    groups = {s: g.to_dict("records") for s, g in ts.groupby("StudyInstanceUID")}
    studies = test["StudyInstanceUID"].tolist(); log(f"{len(studies)} test studies")
    LH, LP = {}, {}
    with Pool(NPROC) as pool:
        for i, (study, vols) in enumerate(pool.imap_unordered(study_volume, [(s, groups.get(s, []), split) for s in studies], chunksize=1), 1):
            LH[study] = head_logit(features(vols)); LP[study] = predict_pixel_logit(encode_study_pixel(vols))
            if i % 100 == 0 or i == len(studies): log(f"{i}/{len(studies)}")
    H = np.stack([LH.get(s, np.zeros(12)) for s in studies]); P = np.stack([LP.get(s, np.zeros(12)) for s in studies])
    def z(A): return (A - A.mean(0)) / (A.std(0) + 1e-6) if len(A) > 1 else A
    E = W_HYB * z(H) + (1 - W_HYB) * z(P)
    probs = 1 / (1 + np.exp(-E))
    sub = pd.DataFrame(probs, columns=LABELS); sub.insert(0, "StudyInstanceUID", studies)
    sub.to_csv("submission.csv", index=False)
    log("wrote submission.csv", sub.shape); print(sub.head(3).to_string())
