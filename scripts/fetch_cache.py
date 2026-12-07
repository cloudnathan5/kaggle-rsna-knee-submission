"""Pull a Kaggle cache (kernel outputs rsna-knee-<cache>-shard-K) to local disk one shard at a time, store each study as a
zstd-compressed uint8 volume, verify, and delete the raw shard before fetching the next. Peak disk ~ one raw shard + output.
usage: KAGGLE_API_TOKEN=... uv run --with numpy,pandas,zstandard python scripts/fetch_cache.py cache3 5 [out_root]
Output: <out_root>/<cache>z/<StudyInstanceUID>.zst  (raw bytes of a [slots, D, S, S] uint8 array)
        <out_root>/<cache>z/index.csv                (StudyInstanceUID, shard, shape) — shape is the same for every study
Resumable: shards whose studies are all present are skipped."""
import os, sys, glob, shutil, subprocess, time
import numpy as np, pandas as pd, zstandard as zstd
from multiprocessing import Pool

cache, nshards = sys.argv[1], int(sys.argv[2])
root = sys.argv[3] if len(sys.argv) > 3 else ".work"
out = os.path.join(root, f"{cache}z"); tmp = os.path.join(root, f"{cache}_dl"); os.makedirs(out, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
VOL = None

def _init(path):
    global VOL; VOL = np.load(path, mmap_mode="r")

def _compress(job):
    i, uid = job
    dst = os.path.join(out, f"{uid}.zst")
    if not os.path.exists(dst):
        b = zstd.ZstdCompressor(level=3).compress(np.ascontiguousarray(VOL[i]).tobytes())
        open(dst + ".part", "wb").write(b); os.replace(dst + ".part", dst)
    return os.path.getsize(dst)

def output_urls(slug):
    """Signed download URLs for a kernel's output files (the CLI can't resume a dropped 14 GB transfer; curl -C - can)."""
    import json, urllib.request
    req = urllib.request.Request(f"https://www.kaggle.com/api/v1/kernels/output?userName=ohioboy&kernelSlug={slug}",
                                 headers={"Authorization": "Bearer " + os.environ.get("KAGGLE_API_TOKEN", "")})
    return {f["fileName"]: f["url"] for f in json.load(urllib.request.urlopen(req, timeout=60))["files"]}

def download_outputs(slug, d):
    names = [n for n in output_urls(slug) if n.endswith((".npy", ".csv"))]
    for name in names:
        dst = os.path.join(d, name)
        for attempt in range(30):                        # fresh signed URL every attempt; -C - resumes the partial file
            url = output_urls(slug)[name]
            rc = subprocess.run(["curl", "-sS", "-L", "-f", "-C", "-", "--retry", "3", "-o", dst, url]).returncode
            if rc == 0: break
            if rc == 22 and os.path.exists(dst) and os.path.getsize(dst) > 0:   # 416 on an already-complete file
                break
            log(f"  {name}: curl rc={rc} at {os.path.getsize(dst)/1e9 if os.path.exists(dst) else 0:.1f} GB, retrying ({attempt+1})"); time.sleep(5)
        else:
            return False
    return True

index = []
for k in range(nshards):
    idx_part = os.path.join(out, f"index_{k}.csv")
    if os.path.exists(idx_part):
        log(f"shard {k}: already done, skipping"); index.append(pd.read_csv(idx_part)); continue
    d = os.path.join(tmp, str(k)); os.makedirs(d, exist_ok=True)
    t0 = time.time(); log(f"shard {k}: downloading rsna-knee-{cache}-shard-{k} ...")
    ok = True if os.environ.get("FETCH_PREDOWNLOADED") else download_outputs(f"rsna-knee-{cache}-shard-{k}", d)   # 1 = files already in <root>/<cache>_dl/<k> (scripts/fetch_to_remote.py)
    vf = glob.glob(os.path.join(d, "volumes_*.npy")); sf = glob.glob(os.path.join(d, "studies_*.csv"))
    if not ok or not vf or not sf:
        log("download failed"); sys.exit(1)
    gb = os.path.getsize(vf[0]) / 1e9; log(f"shard {k}: {gb:.1f} GB in {time.time()-t0:.0f}s ({gb*1e3/max(time.time()-t0,1):.0f} MB/s)")
    uids = pd.read_csv(sf[0])["StudyInstanceUID"].tolist(); v = np.load(vf[0], mmap_mode="r")
    assert len(uids) == v.shape[0], (len(uids), v.shape)
    t1 = time.time()
    with Pool(min(12, os.cpu_count()), initializer=_init, initargs=(vf[0],)) as p:
        sizes = p.map(_compress, list(enumerate(uids)), chunksize=8)
    # verify a sample round-trips byte-for-byte before deleting anything
    rng = np.random.default_rng(k)
    for i in rng.choice(len(uids), min(8, len(uids)), replace=False):
        got = np.frombuffer(zstd.ZstdDecompressor().decompress(open(os.path.join(out, f"{uids[i]}.zst"), "rb").read()), np.uint8).reshape(v.shape[1:])
        assert np.array_equal(got, v[i]), f"verify failed shard {k} study {i}"
    shape = "x".join(map(str, v.shape[1:])); del v
    part = pd.DataFrame({"StudyInstanceUID": uids, "shard": k, "shape": shape}); part.to_csv(idx_part, index=False); index.append(part)
    for extra in glob.glob(os.path.join(d, "meta_*.csv")): shutil.copy(extra, out)
    shutil.rmtree(d)
    log(f"shard {k}: {len(uids)} studies -> {sum(sizes)/1e9:.1f} GB compressed ({gb*1e9/sum(sizes):.2f}x) in {time.time()-t1:.0f}s, verified, raw deleted")

pd.concat(index).to_csv(os.path.join(out, "index.csv"), index=False)
shutil.rmtree(tmp, ignore_errors=True)
log(f"DONE: {sum(len(x) for x in index)} studies in {out}")
