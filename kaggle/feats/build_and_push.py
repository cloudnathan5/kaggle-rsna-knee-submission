import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__)); bb = sys.argv[1] if len(sys.argv) > 1 else "resnet18"; depth = int(sys.argv[2]) if len(sys.argv) > 2 else 16
ftk = sys.argv[3] if len(sys.argv) > 3 else ""   # fine-tune kernel suffix for bb == <arch>ft
res = int(sys.argv[4]) if len(sys.argv) > 4 else 224; cache2 = "--cache2" in sys.argv; cache3 = "--cache3" in sys.argv
name = f"rsna-knee-feats-{bb}" + (f"-{ftk}" if ftk else "") + (f"-d{depth}" if depth != 16 else "") + (f"-r{res}" if res != 224 else ""); d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
src = open(os.path.join(here, "extract_feats.py")).read().replace('os.environ.get("BACKBONE", "resnet18")', json.dumps(bb)).replace('int(os.environ.get("DEPTH", "16"))', str(depth)).replace('int(os.environ.get("RES", "224"))', str(res))
open(os.path.join(d, "extract.py"), "w").write(src)
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "extract.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": (["shigechan/radimagenet-resnet50-official"] if bb == "radr50" else []), "competition_sources": [], "kernel_sources": ([f"ohioboy/rsna-knee-cache3-shard-{k}" for k in range(5)] if cache3 else [f"ohioboy/rsna-knee-cache2-shard-{k}" for k in range(4)] if cache2 else [f"ohioboy/rsna-knee-cache-shard-{k}" for k in range(3)]) + ([f"ohioboy/rsna-knee-ft-{ftk}"] if ftk else []), "model_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
