"""Bundle train_wnn.py + finetune.py into a private T4 kernel. usage: python build_and_push_ft.py <suffix> [--cache2|--cache3|--cache4] [--alt] [--hybrid] [--teacher=<user/dataset>] -- <finetune args>"""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__)); args = sys.argv[1:]; cache2 = "--cache2" in args; cache3 = "--cache3" in args; cache4 = "--cache4" in args
alt = "--alt" in args              # also mount the second-choice-series cache (finetune picks it per-sample via --alt_p)
hybrid = "--hybrid" in args        # train against weak_labels_hybrid.csv (1000 studies relabelled) instead of weak_labels_avg.csv
teacher = next((a.split("=", 1)[1] for a in args if a.startswith("--teacher=")), "")   # private dataset holding ONE teacher .npz -> finetune --teacher
args = [a for a in args if a not in ("--cache2", "--cache3", "--cache4", "--alt", "--hybrid") and not a.startswith("--teacher=")]; suffix = args[0]; targs = args[args.index("--") + 1:] if "--" in args else []
src = open(os.path.join(here, "..", "train", "train_wnn.py")).read().replace('if __name__ == "__main__":\n    main()\n', "")
src += "\n\n" + open(os.path.join(here, "finetune.py")).read()
src += f'''
import glob
LAB = os.path.dirname(sorted(glob.glob("/kaggle/input/*/*/*/gold_58.csv") + glob.glob("/kaggle/input/*/gold_58.csv"))[0])
ARCH = ({json.dumps(targs)}[{json.dumps(targs)}.index("--arch") + 1] if "--arch" in {json.dumps(targs)} else "resnet18")
WTS = sorted(glob.glob(f"/kaggle/input/*/*/*/{{ARCH}}_imagenet.pt") + glob.glob(f"/kaggle/input/*/{{ARCH}}_imagenet.pt"))   # nested or flat mount
ARGS = ["--cache", "/kaggle/input", "--weak", LAB + "/{json.dumps('weak_labels_hybrid.csv' if hybrid else 'weak_labels_avg.csv')[1:-1]}", "--gold", LAB + "/gold_58.csv", "--out", "/kaggle/working"] + (["--weights", WTS[0]] if WTS else []) + {json.dumps(targs)}
TEA = {json.dumps(teacher.split("/")[-1])}
if TEA:
    TNPZ = sorted(glob.glob(f"/kaggle/input/*/*/{{TEA}}/*.npz") + glob.glob(f"/kaggle/input/{{TEA}}/*.npz")); assert len(TNPZ) == 1, TNPZ
    ARGS += ["--teacher", TNPZ[0]]
print("ARGS", ARGS, flush=True)
main_ft(ARGS)
'''
name = f"rsna-knee-ft-{suffix}"; d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "train.py"), "w").write(src)
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "train.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["ohioboy/rsna-knee-labels"] + ([teacher] if teacher else []), "competition_sources": [],
           "kernel_sources": ([f"ohioboy/rsna-knee-cache4-shard-{k}" for k in range(8)] if cache4 else [f"ohioboy/rsna-knee-cache3-shard-{k}" for k in range(5)] if cache3 else [f"ohioboy/rsna-knee-cache2-shard-{k}" for k in range(4)] if cache2 else [f"ohioboy/rsna-knee-cache-shard-{k}" for k in range(3)])
                              + (([f"ohioboy/rsna-knee-cache3alt-shard-{k}" for k in range(5)] if cache3 else [f"ohioboy/rsna-knee-cache2alt-shard-{k}" for k in range(4)] if cache2 else []) if alt else [])
                              + ["ohioboy/rsna-knee-feats-resnet18"], "model_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
