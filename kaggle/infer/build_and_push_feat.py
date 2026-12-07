"""Push infer_feat.py as the hybrid private submission kernel (T4). usage: python build_and_push_feat.py <suffix> <feats-kernel> <head-kernel>"""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__)); suffix, featk, headk = sys.argv[1:4]
name = f"rsna-knee-hyb-submit-{suffix}"; d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "infer_feat.py"), "w").write(open(os.path.join(here, "infer_feat.py")).read())
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "infer_feat.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["ohioboy/rsna-knee-wheels"], "competition_sources": ["rsna-knee-abnormality-detection"],
           "kernel_sources": [f"ohioboy/{featk}", f"ohioboy/{headk}"], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
