"""Extract frozen ImageNet backbone features per slice from the uint8 cache (GPU kernel, internet on for weights).
Output: feats_<backbone>.npy [n_studies, 5 slots, 16 slices, C] float16, studies.csv, and the backbone state_dict for offline reuse.
"""
import os, glob, time, json
import numpy as np, pandas as pd, torch, torchvision
BACKBONE = os.environ.get("BACKBONE", "resnet18")
SLOTS = [0, 2, 4, 1, 3]; DEPTH = int(os.environ.get("DEPTH", "16")); RES = int(os.environ.get("RES", "224")); BATCH = 256
TRIPLET, SPAN = False, (0.0, 1.0)   # overridden by the fine-tune kernel's geometry.json for <arch>ft backbones


def slice_index(DC, depth, triplet, span):
    """Slice indices used everywhere (finetune eval path, extraction, inference): [depth] or [depth, 3] for triplets."""
    zs = np.round(np.linspace(span[0] * (DC - 1), span[1] * (DC - 1), depth)).astype(int)
    return np.clip(np.stack([zs - 1, zs, zs + 1], 1), 0, DC - 1) if triplet else zs
dev = "cuda" if torch.cuda.is_available() else "cpu"
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

vols, studies = [], []
for f in sorted(glob.glob("/kaggle/input/**/volumes_*.npy", recursive=True)):
    k = os.path.basename(f).split("_")[1].split(".")[0]
    studies += pd.read_csv(os.path.join(os.path.dirname(f), f"studies_{k}.csv"))["StudyInstanceUID"].tolist()
    vols.append(np.load(f, mmap_mode="r"))
n = sum(v.shape[0] for v in vols); log("studies", n)

if BACKBONE == "resnet18":
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); C = 512
elif BACKBONE == "resnet50":
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2); C = 2048
elif BACKBONE == "effb0":
    net = torchvision.models.efficientnet_b0(weights=torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1); C = 1280
elif BACKBONE.endswith("ft"):   # our fine-tuned backbone (output of a rsna-knee-ft-* kernel): resnet18ft / resnet34ft / effb0ft
    arch = BACKBONE[:-2]
    net = {"resnet18": torchvision.models.resnet18, "resnet34": torchvision.models.resnet34, "effb0": torchvision.models.efficientnet_b0}[arch](weights=None); C = 1280 if arch == "effb0" else 512
    cks = sorted(glob.glob(f"/kaggle/input/*/*/*/{BACKBONE}_imagenet.pt") + glob.glob(f"/kaggle/input/*/{BACKBONE}_imagenet.pt"))   # nested or flat mount
    assert len(cks) == 1, cks; ck = cks[0]
    gft = os.path.join(os.path.dirname(ck), "geometry.json")          # written by finetune.py next to the checkpoint
    if os.path.exists(gft):
        GFT = json.load(open(gft)); TRIPLET = bool(GFT.get("triplet", False)); SPAN = (float(GFT.get("span_lo", 0.0)), float(GFT.get("span_hi", 1.0)))
        print("fine-tune geometry", GFT, flush=True)
        if int(GFT.get("depth", DEPTH)) != DEPTH or int(GFT.get("res", RES)) != RES: print("WARNING: extraction depth/res differ from fine-tune", DEPTH, RES, flush=True)
    if hasattr(net, "fc"): net.fc = torch.nn.Identity()
    else: net.classifier = torch.nn.Identity()
    net.load_state_dict(torch.load(ck, map_location="cpu"), strict=True); print("loaded", ck)
elif BACKBONE == "radr50":   # RadImageNet ResNet50 (MIT), checkpoint keys are backbone.<child_idx>.*
    net = torchvision.models.resnet50(weights=None); C = 2048
    ck = sorted(glob.glob("/kaggle/input/**/ResNet50.pt", recursive=True))[0]; sd = torch.load(ck, map_location="cpu")
    names = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"]
    sd = {names[int(k.split(".")[1])] + "." + ".".join(k.split(".")[2:]): v for k, v in sd.items() if k.startswith("backbone.")}
    r = net.load_state_dict(sd, strict=False); print("radr50 missing", r.missing_keys, "unexpected", r.unexpected_keys[:3])
TAG = BACKBONE + (f"d{DEPTH}" if DEPTH != 16 else "")
torch.save(net.state_dict(), f"/kaggle/working/{BACKBONE}_imagenet.pt")
if hasattr(net, "fc"): net.fc = torch.nn.Identity()
else: net.classifier = torch.nn.Identity()
net = net.to(dev).eval().half()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1).half(); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1).half()

out = np.lib.format.open_memmap(f"/kaggle/working/feats_{TAG}.npy", mode="w+", dtype=np.float16, shape=(n, len(SLOTS), DEPTH, C))
DC = vols[0].shape[2]; SIDE = vols[0].shape[3]; zs = slice_index(DC, DEPTH, TRIPLET, SPAN); CH = 3 if TRIPLET else 1
json.dump(dict(depth=DEPTH, res=RES, cache_depth=int(DC), cache_side=int(SIDE), slots=SLOTS, backbone=BACKBONE, triplet=TRIPLET, span_lo=SPAN[0], span_hi=SPAN[1]), open("/kaggle/working/geometry.json", "w"))
log("slices", zs.tolist() if zs.ndim == 1 else zs[:, 1].tolist(), "triplet", TRIPLET)
t0 = time.time(); j = 0
with torch.no_grad():
    for v in vols:
        for i in range(v.shape[0]):
            x = torch.from_numpy(np.ascontiguousarray(np.asarray(v[i])[SLOTS][:, zs])).to(dev)   # 5,DEPTH,[3,]SIDE,SIDE uint8
            x = x.reshape(-1, CH, SIDE, SIDE).half().div_(255)
            if SIDE != RES: x = torch.nn.functional.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False)
            x = ((x if TRIPLET else x.expand(-1, 3, -1, -1)) - mean) / std
            f = torch.cat([net(x[a:a + BATCH]) for a in range(0, x.shape[0], BATCH)])            # 80, C
            out[j] = f.reshape(len(SLOTS), DEPTH, C).cpu().numpy().astype(np.float16); j += 1
            if j % 250 == 0 or j == n: log(f"{j}/{n}  {time.time()-t0:.0f}s"); out.flush()
out.flush(); pd.DataFrame({"StudyInstanceUID": studies}).to_csv("/kaggle/working/studies.csv", index=False)
log("DONE", out.shape)
