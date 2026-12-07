"""Bundle train_wnn.py + train_feat.py into one private kernel. usage: python build_and_push_head.py <suffix> <feats-kernel-suffix> [--gpu] [--ft <kernel>] [--targets=<user/dataset>:<file.csv>] -- <train_feat args>"""
import os, sys, json, subprocess
here = os.path.dirname(os.path.abspath(__file__)); args = sys.argv[1:]; gpu = "--gpu" in args; args = [a for a in args if a != "--gpu"]
targets = next((a.split("=", 1)[1] for a in args if a.startswith("--targets=")), "")   # "<user/dataset>:<file.csv>" replaces weak_labels_avg.csv as the training targets
args = [a for a in args if not a.startswith("--targets=")]
ftk = None
if "--ft" in args: i = args.index("--ft"); ftk = args[i + 1]; args = args[:i] + args[i + 2:]   # also mount a fine-tune kernel so train_feat can score its CNN head
suffix, featk = args[0], args[1]; targs = args[args.index("--") + 1:] if "--" in args else []
src = open(os.path.join(here, "..", "train", "train_wnn.py")).read().replace('if __name__ == "__main__":\n    main()\n', "")
src += "\n\n" + open(os.path.join(here, "train_feat.py")).read()
src += f'''
import glob
LAB = os.path.dirname(sorted(glob.glob("/kaggle/input/**/gold_58.csv", recursive=True))[0])
TG = {json.dumps(targets)}
TGF = (sorted(glob.glob(f"/kaggle/input/*/*/{{TG.split(':')[0].split('/')[-1]}}/{{TG.split(':')[1]}}") + glob.glob(f"/kaggle/input/{{TG.split(':')[0].split('/')[-1]}}/{{TG.split(':')[1]}}")) if TG else [])
if TG: assert len(TGF) == 1, TGF
ARGS = ["--feats", "/kaggle/input", "--weak", TGF[0] if TG else LAB + "/weak_labels_avg.csv", "--gold", LAB + "/gold_58.csv", "--out", "/kaggle/working"] + {json.dumps(targs)}
print("ARGS", ARGS, flush=True)
main_feat(ARGS)
'''
name = f"rsna-knee-fhead-{suffix}"; d = os.path.join(here, "build", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "train.py"), "w").write(src)
json.dump({"id": f"ohioboy/{name}", "title": name, "code_file": "train.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False, **({"machine_shape": "NvidiaTeslaT4"} if gpu else {}),
           "dataset_sources": ["ohioboy/rsna-knee-labels"] + ([targets.split(":")[0]] if targets else []), "competition_sources": [], "kernel_sources": [f"ohioboy/rsna-knee-feats-{featk}"] + ([f"ohioboy/{ftk}"] if ftk else []), "model_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
r = subprocess.run(["uvx", "kaggle", "kernels", "push", "-p", d], env=env, capture_output=True, text=True)
print(name, "->", (r.stdout + r.stderr).strip().splitlines()[-1])
