"""Train the weightless (WNN tuple) head locally on features from scripts/extract_local.py — same code the Kaggle head kernels run:
train_wnn.py + train_feat.py concatenated exactly as kaggle/feats/build_and_push_head.py bundles them, then main_feat().
usage: .work/gpuenv/bin/python scripts/head_local.py <run_dir> [train_feat args...]
default args = the shipped final-head config: --model sgd --T 8 --neurons 20000 --nbits 4 --epochs 30 --lr 0.05 --final
Writes <run_dir>/head/head.npz."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
run = sys.argv[1]; extra = sys.argv[2:] or "--model sgd --T 8 --neurons 20000 --nbits 4 --epochs 30 --lr 0.05 --final".split()
src = open(os.path.join(root, "kaggle", "train", "train_wnn.py")).read().replace('if __name__ == "__main__":\n    main()\n', "")
src += "\n\n" + open(os.path.join(root, "kaggle", "feats", "train_feat.py")).read()
out = os.path.join(run, "head"); os.makedirs(out, exist_ok=True)
g = {"__name__": "bundle"}
exec(compile(src, "train_wnn+train_feat", "exec"), g)
# HEAD_WEAK: the label table the head trains on (default the public weak blend, as every shipped head so far)
g["main_feat"](["--feats", os.path.join(run, "feats"), "--weak", os.environ.get("HEAD_WEAK") or os.path.join(root, "data/labels/weak_labels_avg.csv"),
                "--gold", os.path.join(root, "data/labels/gold_58.csv"), "--out", out] + extra)
