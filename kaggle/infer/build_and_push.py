"""Push infer.py as the private submission kernel. usage: python build_and_push.py <final-kernel-suffix> [kernel-suffix]"""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__))
final = sys.argv[1]; suffix = sys.argv[2] if len(sys.argv) > 2 else final
name = f"rsna-knee-wnn-submit-{suffix}"
d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "infer.py"), "w").write(open(os.path.join(here, "infer.py")).read())
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "infer.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
           "dataset_sources": ["ohioboy/rsna-knee-wheels"], "competition_sources": ["rsna-knee-abnormality-detection"],
           "kernel_sources": [f"ohioboy/rsna-knee-wnn-{final}"], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
