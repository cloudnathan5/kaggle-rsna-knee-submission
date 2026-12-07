"""Download a Kaggle cache straight onto another machine (e.g. the DGX Spark) without putting the Kaggle token there:
this side mints short-lived signed URLs for each kernel output file and the remote curls them (-C - resumes; fresh URL per attempt).
The remote then compresses with `FETCH_PREDOWNLOADED=1 python scripts/fetch_cache.py <cache> <n>`.
usage: KAGGLE_API_TOKEN=... python scripts/fetch_to_remote.py <ssh-host> <remote project dir> <cache> <nshards> [shard ...]"""
import sys, os, subprocess, time, json, urllib.request, shlex
host, rdir, cache, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); shards = [int(x) for x in sys.argv[5:]] or list(range(n))
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

def output_urls(slug):
    req = urllib.request.Request(f"https://www.kaggle.com/api/v1/kernels/output?userName=ohioboy&kernelSlug={slug}",
                                 headers={"Authorization": "Bearer " + os.environ["KAGGLE_API_TOKEN"]})
    return {f["fileName"]: f["url"] for f in json.load(urllib.request.urlopen(req, timeout=60))["files"]}

for k in shards:
    slug = f"rsna-knee-{cache}-shard-{k}"; d = f"{rdir}/.work/{cache}_dl/{k}"
    names = [x for x in output_urls(slug) if x.endswith((".npy", ".csv"))]; t0 = time.time()
    for name in names:
        dst = f"{d}/{name}"
        for attempt in range(30):
            url = output_urls(slug)[name]
            rc = subprocess.run(["ssh", host, f"mkdir -p {shlex.quote(d)} && curl -sS -L -f -C - --retry 3 -o {shlex.quote(dst)} {shlex.quote(url)}"]).returncode
            if rc == 0: break
            if rc == 22 and subprocess.run(["ssh", host, f"test -s {shlex.quote(dst)}"]).returncode == 0: break   # 416 on a complete file
            log(f"  {slug}/{name}: rc={rc}, retrying ({attempt + 1})"); time.sleep(5)
        else:
            log(f"FAILED {slug}/{name}"); sys.exit(1)
    log(f"{slug}: {len(names)} files in {time.time() - t0:.0f}s")
log("all shards downloaded")
