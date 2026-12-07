"""Push infer_ens.py (hybrid head + pixel WNN ensemble) as a private T4 submission kernel.
usage: python build_and_push_ens.py <suffix> <feats-kernel> <head-kernel> <pixel-final-kernel>"""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__)); suffix, featk, headk, pixk = sys.argv[1:5]
name = f"rsna-knee-ens-submit-{suffix}"; d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "infer_ens.py"), "w").write(open(os.path.join(here, "infer_ens.py")).read())
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "infer_ens.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["ohioboy/rsna-knee-wheels"], "competition_sources": ["rsna-knee-abnormality-detection"],
           "kernel_sources": [f"ohioboy/{featk}", f"ohioboy/{headk}", f"ohioboy/{pixk}"], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
