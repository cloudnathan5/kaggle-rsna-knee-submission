"""Package a scripts/train_local.py run (+ its local WNN head) as a PRIVATE Kaggle dataset laid out the way
kaggle/infer/infer_multi.py expects an "ft" member: <arch>ft_imagenet.pt, finetune_full.pt, geometry.json, head.npz.
usage: KAGGLE_API_TOKEN=... python scripts/package_model.py <run_dir> <dataset-slug>
then:  python kaggle/infer/build_and_push_multi.py <sfx> both:ds=<slug>:ds=<slug>:0.75:0.25 ..."""
import os, sys, json, shutil, subprocess
run, slug = sys.argv[1], sys.argv[2]
g = json.load(open(os.path.join(run, "geometry.json")))
if int(g["cache_side"]) == 256 and int(g["cache_depth"]) == 48: g.setdefault("cropmm", 150)   # v3 cache: 150 mm physical crop
d = os.path.join(".work", "pkg", slug); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
need = {"backbone.pt": f"{g['arch']}ft_imagenet.pt", "full.pt": "finetune_full.pt", os.path.join("head", "head.npz"): "head.npz"}
for src, dst in need.items():
    assert os.path.exists(os.path.join(run, src)), f"missing {src} in {run}"
    shutil.copy(os.path.join(run, src), os.path.join(d, dst))
json.dump(g, open(os.path.join(d, "geometry.json"), "w"))
json.dump({"title": slug, "id": f"ohioboy/{slug}", "licenses": [{"name": "CC0-1.0"}]}, open(os.path.join(d, "dataset-metadata.json"), "w"))
print("packaged", sorted(os.listdir(d)))
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "datasets", "create", "-p", d], env=env, capture_output=True, text=True)   # private by default
out = (r.stdout + r.stderr).strip()
if "already" in out.lower():
    r = subprocess.run(["uvx", "kaggle", "datasets", "version", "-p", d, "-m", "update"], env=env, capture_output=True, text=True); out = (r.stdout + r.stderr).strip()
print(out.splitlines()[-1] if out else "(no output)")
