"""Build per-shard kernel folders from preprocess.py and push them to Kaggle.
usage: python build_and_push.py <nshards> [limit] [--shards 0,2]
"""
import os, sys, json, subprocess, shutil
here = os.path.dirname(os.path.abspath(__file__))
nshards = int(sys.argv[1]); limit = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 0
shards = list(range(nshards))
if "--shards" in sys.argv: shards = [int(x) for x in sys.argv[sys.argv.index("--shards") + 1].split(",")]
v2 = "--v2" in sys.argv; v3 = "--v3" in sys.argv; v4 = "--v4" in sys.argv
# v4: same 150 mm physical crop as v3 but 384 px (0.39 mm/px vs 0.586) and 32 slices.
# 32 is not a loss: native series average 33.6 slices (819k slices / 24371 series), so v3's 48 was already upsampling.
if v4: GEO, prefix = dict(D=32, RESIZE=384, CROP=0, NSLOT=5, CROPMM=150), "rsna-knee-cache4"
elif v3: GEO, prefix = dict(D=48, RESIZE=256, CROP=0, NSLOT=5, CROPMM=150), "rsna-knee-cache3"
elif v2: GEO, prefix = dict(D=40, RESIZE=320, CROP=256, NSLOT=5, CROPMM=0), "rsna-knee-cache2"
else: GEO, prefix = dict(D=32, RESIZE=192, CROP=0, NSLOT=6, CROPMM=0), "rsna-knee-cache"
# --alt: same geometry, but each slot takes its SECOND-choice series where one exists (recovers the 12.5% of series the primary drops).
# Name must contain "alt" so load_cache can separate the two caches when both are mounted under /kaggle/input.
GEO["ALT"] = 1 if "--alt" in sys.argv else 0
if GEO["ALT"]: prefix += "alt"
v5 = "--v5" in sys.argv
if v5:   # the public 0.945 reader (vendored fastread_pub.py) -> [n, 1, 96, IMG, IMG]; IMG via --img (default 288)
    IMG = int(sys.argv[sys.argv.index("--img") + 1]) if "--img" in sys.argv else 288
    GEO, prefix = dict(IMG=IMG), f"rsna-knee-cache5-{IMG}"
    src = open(os.path.join(here, "..", "infer", "fastread_pub.py")).read() + "\n\n" + open(os.path.join(here, "preprocess_v5.py")).read()
else: src = open(os.path.join(here, "preprocess.py")).read()
build = os.environ.get("BUILD_DIR", os.path.join(here, "build"))
for sh in shards:
    name = f"{prefix}-{'probe' if limit else 'shard'}-{sh}"
    d = os.path.join(build, name); os.makedirs(d, exist_ok=True)
    code = src.replace("__SHARD__", str(sh)).replace("__NSHARDS__", str(nshards)).replace("__LIMIT__", str(limit))
    for k, v in GEO.items(): code = code.replace(f"__{k}__", str(v))
    open(os.path.join(d, "preprocess.py"), "w").write(code)
    json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "preprocess.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
               "enable_internet": True, "dataset_sources": [], "competition_sources": ["rsna-knee-abnormality-detection"],
               "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
    r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
    print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
