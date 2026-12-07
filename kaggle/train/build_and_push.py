"""Bundle train_wnn.py + an argument list into a single private Kaggle script kernel and push it.
usage: python build_and_push.py <kernel-suffix> [--gpu] -- <train_wnn args...>
The kernel mounts ohioboy/rsna-knee-cache and ohioboy/rsna-knee-labels; paths are discovered at runtime.
"""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]; gpu = "--gpu" in args; from_shards = "--from-shards" in args; args = [a for a in args if a not in ("--gpu", "--from-shards")]
suffix = args[0]; train_args = args[args.index("--") + 1:] if "--" in args else []
src = open(os.path.join(here, "train_wnn.py")).read().replace('if __name__ == "__main__":\n    main()\n', "")
wrapper = f'''
import glob, os, sys, subprocess
CACHE = "/kaggle/input"   # load_cache globs volumes_*.npy recursively (shard kernels or the dataset)
LAB = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gold_58.csv", recursive=True))[0])
ARGS = {json.dumps(train_args)}
ARGS = ["--cache", CACHE, "--weak", LAB + "/weak_labels_avg.csv", "--gold", LAB + "/gold_58.csv", "--out", "/kaggle/working",
        "--save_addr", "/kaggle/working/packed_bits.npz"] + ARGS
print("ARGS", ARGS, flush=True)
main(ARGS)
'''
name = f"rsna-knee-wnn-{suffix}"
d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "train.py"), "w").write(src + wrapper)
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "train.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False, **({"machine_shape": "NvidiaTeslaT4"} if gpu else {}),
           "dataset_sources": (["ohioboy/rsna-knee-labels"] if from_shards else ["ohioboy/rsna-knee-cache", "ohioboy/rsna-knee-labels"]), "competition_sources": [],
           "kernel_sources": ([f"ohioboy/rsna-knee-cache-shard-{k}" for k in range(3)] if from_shards else []), "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
