"""Push infer_multi.py as a private T4 submission kernel.
usage: python build_and_push_multi.py <suffix> <feats-kernel>:<head-kernel>:<weight> [...]
e.g.   python build_and_push_multi.py blend3 rsna-knee-feats-effb0ft-eb0a:rsna-knee-fhead-eb0final:0.4 ..."""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__)); FLIP = "--flip" in sys.argv; sys.argv = [a for a in sys.argv if a != "--flip"]
# Pin the Docker image: every submission built on the Python 3.13 image (gcr ...2757e0c7, from ~2026-10-03) scored "A system error"
# (mix6f/mix6s/mix6b), while ens6/mix6 on this 3.12 image scored fine. --image=<ref> overrides, --image=latest drops the pin.
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
for a in [a for a in sys.argv if a.startswith("--image=")]: IMAGE = a.split("=", 1)[1]; sys.argv.remove(a)
KEVAL = "0"
for a in [a for a in sys.argv if a.startswith("--keval=")]: KEVAL = a.split("=", 1)[1]; sys.argv.remove(a)   # raptor members: windows scored per study
suffix = sys.argv[1]
members = []
for a in sys.argv[2:]:
    # "<feats>:<head>:<w>"                                  WNN head on frozen features
    # "ft:<ft-kernel>:<w>"                                   the fine-tuned CNN's own classifier
    # "both:<ft>:<head>:<w_cnn>:<w_wnn>"                     BOTH heads off one backbone pass (~0 extra runtime).
    #   No feats kernel: the backbone comes from the ft kernel, so we avoid mounting ~226 MB of unused feats_*.npy.
    parts = a.split(":")
    if parts[0] == "both": members.append(dict(ft=parts[1], head=parts[2], w_cnn=float(parts[3]), w_wnn=float(parts[4])))
    elif parts[0] == "ft": members.append(dict(ft=parts[1], w=float(parts[2])))
    else: members.append(dict(zip(("feats", "head"), parts[:2]), w=float(parts[2])))
# a slug written as ds=<name> is a private DATASET (e.g. a locally trained model uploaded with scripts/package_model.py), not a kernel output
DS = {m[k][3:] for m in members for k in ("feats", "head", "ft") if k in m and m[k].startswith("ds=")}
for m in members:
    for k in ("feats", "head", "ft"):
        if k in m and m[k].startswith("ds="): m[k] = m[k][3:]
name = f"rsna-knee-multi-submit-{suffix}"; d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "infer_multi.py"), "w").write(open(os.path.join(here, "infer_multi.py")).read().replace("__MEMBERS__", json.dumps(members)).replace('"__FASTREAD_SRC__"', repr(open(os.path.join(here, "fastread_pub.py")).read())).replace('"__KEVAL__"', repr(KEVAL)).replace("__FLIP__", str(FLIP)))
srcs = sorted({f"ohioboy/{m[k]}" for m in members for k in ("feats", "head", "ft") if k in m and m[k] not in DS})
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "infer_multi.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["ohioboy/rsna-knee-wheels"] + [f"ohioboy/{d}" for d in sorted(DS)], "competition_sources": ["rsna-knee-abnormality-detection"],
           "kernel_sources": srcs, "model_sources": [],
           **({} if IMAGE == "latest" else {"docker_image": IMAGE, "docker_image_pinning_type": "original"})}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
