"""RSNA Knee: build a uint8 volume cache from the raw DICOM mount.

Per study we keep up to 6 series "slots":
  (Sagittal,FS) (Sagittal,nonFS) (Coronal,FS) (Coronal,nonFS) (Axial,FS) (Axial,nonFS)
Each series -> slices sorted by position along the slice normal, resized to SxS,
intensity clipped to [p0.5, p99.5] and scaled to uint8, depth resampled to D slices.
Output: volumes_<shard>.npy  [n, 6, D, S, S] uint8  (memmap, written incrementally)
        meta_<shard>.csv     one row per (study, slot) with provenance + geometry
        studies_<shard>.csv  study order in the npy file
Constants below are substituted by build_and_push.py for each shard.
"""
import os, sys, time, json, glob, subprocess, traceback
SHARD = __SHARD__
NSHARDS = __NSHARDS__
LIMIT = __LIMIT__          # 0 = all studies in this shard
D, RESIZE, CROP, NSLOT, CROPMM = __D__, __RESIZE__, __CROP__, __NSLOT__, __CROPMM__   # v1: 32,192,0,6,0  v2: 40,320,256,5,0  v3: 48,256,0,5,150
ALT = __ALT__   # 1 = prefer the SECOND-best candidate series per slot, recovering the 3037/24371 series the primary cache discards
S = CROP if CROP else RESIZE


def mm_crop(arr, ds):
    """Centre crop a fixed physical field of view (CROPMM x CROPMM mm) using PixelSpacing; zero-pad if the FOV is smaller."""
    sp = getattr(ds, "PixelSpacing", None)
    if not CROPMM or not sp: return arr
    ch, cw = int(round(CROPMM / float(sp[0]))), int(round(CROPMM / float(sp[1])))
    h, w = arr.shape; ph, pw = max(0, ch - h), max(0, cw - w)
    if ph or pw: arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
    h, w = arr.shape; y0, x0 = (h - ch) // 2, (w - cw) // 2
    return arr[y0:y0 + ch, x0:x0 + cw]


def resize(arr, n):
    if arr.shape == (n, n): return arr
    return cv2.resize(arr, (n, n), interpolation=cv2.INTER_AREA if min(arr.shape) >= n else cv2.INTER_LINEAR)
NPROC = 4

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "python-gdcm"], check=False)

import numpy as np, pandas as pd, cv2, pydicom
cv2.setNumThreads(1)
from multiprocessing import Pool

ROOT = (glob.glob("/kaggle/input/**/rsna-knee-abnormality-detection", recursive=True) or ["/kaggle/input/competitions/rsna-knee-abnormality-detection"])[0]
OUT = "/kaggle/working"
SLOTS = [("Sagittal", 1), ("Sagittal", 0), ("Coronal", 1), ("Coronal", 0), ("Axial", 1), ("Axial", 0)][:NSLOT]

def read_series(sdir):
    """Return (vol uint8 [D,S,S], info dict). Raises on total failure."""
    files = sorted(glob.glob(os.path.join(sdir, "*.dcm")))
    slices, bad, ts = [], 0, set()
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
            ts.add(str(ds.file_meta.TransferSyntaxUID.name) if hasattr(ds, "file_meta") else "?")
            slices.append((pos, int(inst) if inst is not None else len(slices), arr, ds))
        except Exception:
            bad += 1
    if not slices:
        raise RuntimeError(f"no readable slices in {sdir} ({bad} bad)")
    if all(s[0] is not None for s in slices):
        slices.sort(key=lambda s: (s[0], s[1]))
    else:
        slices.sort(key=lambda s: s[1])
    ds0 = slices[0][3]
    h0, w0 = slices[0][2].shape
    if CROPMM: imgs = [resize(mm_crop(s[2], s[3]), RESIZE) for s in slices]
    else: imgs = [cv2.resize(s[2], (RESIZE, RESIZE), interpolation=cv2.INTER_AREA) if s[2].shape != (RESIZE, RESIZE) else s[2] for s in slices]
    vol = np.stack(imgs).astype(np.float32)
    if CROP:
        o = (RESIZE - CROP) // 2; vol = vol[:, o:o + CROP, o:o + CROP]
    lo, hi = np.percentile(vol, [0.5, 99.5])
    if hi <= lo: hi = lo + 1
    vol = np.clip((vol - lo) / (hi - lo), 0, 1)
    n = vol.shape[0]
    idx = np.clip(np.round(np.linspace(0, n - 1, D)).astype(int), 0, n - 1)
    vol = (vol[idx] * 255).astype(np.uint8)
    pos_list = [s[0] for s in slices]
    spacing = getattr(ds0, "PixelSpacing", None)
    info = dict(n_slices=n, n_bad=bad, rows=h0, cols=w0,
                px_spacing=float(spacing[0]) if spacing else np.nan,
                slice_thickness=float(getattr(ds0, "SliceThickness", np.nan) or np.nan),
                spacing_between=float(getattr(ds0, "SpacingBetweenSlices", np.nan) or np.nan),
                pos_range=(pos_list[-1] - pos_list[0]) if pos_list[0] is not None else np.nan,
                manufacturer=str(getattr(ds0, "Manufacturer", "")), model=str(getattr(ds0, "ManufacturerModelName", "")),
                field=str(getattr(ds0, "MagneticFieldStrength", "")), series_desc=str(getattr(ds0, "SeriesDescription", "")),
                transfer_syntax="|".join(sorted(ts)), lo=float(lo), hi=float(hi))
    return vol, info

def process_study(args):
    study, rows = args
    t0 = time.time()
    vols = np.zeros((NSLOT, D, S, S), np.uint8); metas = []
    for k, (plane, fs) in enumerate(SLOTS):
        cands = [r for r in rows if r["Anatomical_Plane"] == plane and int(r["Fluid_Sensitive"]) == fs]
        if not cands:
            metas.append(dict(StudyInstanceUID=study, slot=k, present=0)); continue
        # pick the candidate with the most files (ties -> UID order)
        counts = []
        for r in cands:
            sdir = os.path.join(ROOT, "train_series", study, r["SeriesInstanceUID"])
            try: nf = len(os.listdir(sdir))
            except Exception: nf = 0
            counts.append((-nf, r["SeriesInstanceUID"], sdir, r))
        counts.sort()
        if ALT and len(counts) > 1: counts = counts[1:] + counts[:1]   # alternate view; slots with a single candidate stay identical to the primary cache
        done = False
        for _, suid, sdir, r in counts:
            try:
                vol, info = read_series(sdir)
                vols[k] = vol
                metas.append(dict(StudyInstanceUID=study, slot=k, present=1, SeriesInstanceUID=suid,
                                  Fat_Suppression=int(r["Fat_Suppression"]), n_cands=len(cands), **info))
                done = True; break
            except Exception as e:
                metas.append(dict(StudyInstanceUID=study, slot=k, present=0, SeriesInstanceUID=suid, error=str(e)[:200]))
        if not done and metas[-1].get("present") != 0:
            metas.append(dict(StudyInstanceUID=study, slot=k, present=0))
    return study, vols, metas, time.time() - t0

def main():
    ts = pd.read_csv(os.path.join(ROOT, "train_series.csv"))
    studies = sorted(ts["StudyInstanceUID"].unique())
    mine = [s for i, s in enumerate(studies) if i % NSHARDS == SHARD]
    if LIMIT: mine = mine[:LIMIT]
    groups = {s: g.to_dict("records") for s, g in ts[ts.StudyInstanceUID.isin(mine)].groupby("StudyInstanceUID")}
    print(f"shard {SHARD}/{NSHARDS}: {len(mine)} studies, root={ROOT}", flush=True)
    out = np.lib.format.open_memmap(os.path.join(OUT, f"volumes_{SHARD}.npy"), mode="w+", dtype=np.uint8, shape=(len(mine), NSLOT, D, S, S))
    pd.DataFrame({"StudyInstanceUID": mine}).to_csv(os.path.join(OUT, f"studies_{SHARD}.csv"), index=False)
    order = {s: i for i, s in enumerate(mine)}
    all_meta, t0 = [], time.time()
    with Pool(NPROC) as pool:
        for n, (study, vols, metas, dt) in enumerate(pool.imap_unordered(process_study, [(s, groups[s]) for s in mine], chunksize=1), 1):
            out[order[study]] = vols; all_meta += metas
            if n % 25 == 0 or n == len(mine):
                el = time.time() - t0
                print(f"{n}/{len(mine)} studies  {el/60:.1f} min  {el/n:.2f} s/study  eta {(len(mine)-n)*el/n/60:.1f} min", flush=True)
                pd.DataFrame(all_meta).to_csv(os.path.join(OUT, f"meta_{SHARD}.csv"), index=False)
                out.flush()
    out.flush(); pd.DataFrame(all_meta).to_csv(os.path.join(OUT, f"meta_{SHARD}.csv"), index=False)
    m = pd.DataFrame(all_meta)
    print("present per slot:", m[m.present == 1].groupby("slot").size().to_dict())
    if "transfer_syntax" in m: print("transfer syntaxes:", m.transfer_syntax.value_counts().to_dict())
    if "error" in m: print("errors:", m.error.dropna().head(10).tolist())
    print(f"DONE shard {SHARD} in {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
