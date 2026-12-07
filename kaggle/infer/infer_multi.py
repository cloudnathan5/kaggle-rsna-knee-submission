"""Multi-member hybrid submission: raw test DICOM -> per-geometry cache-equivalent volumes -> each member's backbone
features -> its WNN tuple head -> z-scored logits blended with fixed weights -> submission.csv.
Each DICOM series is decoded once; every geometry needed by the members is derived from the same decoded slices,
reproducing preprocess.py exactly (resize, optional center crop, percentile normalisation, depth resampling).
MEMBERS is stamped in by build_and_push_multi.py: [{"feats": <feats kernel slug>, "head": <head kernel slug>, "w": weight}, ...].
No internet. Codec wheels come from rsna-knee-wheels.
"""
import os, sys, glob, time, json, subprocess
import numpy as np, pandas as pd
T0 = time.time()
SHARD = os.environ.get("RSNA_SHARD")                 # set only in a shard worker process (see the coordinator below)
def log(*a): print(f"[{time.time()-T0:7.1f}s]" + (f"[shard {SHARD}]" if SHARD is not None else ""), *a, flush=True)

MEMBERS = __MEMBERS__
FASTREAD_SRC = "__FASTREAD_SRC__"   # stamped by the build scripts: source of kaggle/infer/fastread_pub.py (v5 members' reader)
KEVAL = int("__KEVAL__" if "__KEVAL__".isdigit() else 0)   # stamped by build_and_push_multi --keval=N: score raptor members on N windows instead of their trained k_eval
FLIP = __FLIP__   # test-time augmentation: also run each member on the left-right flipped input (training used v[..., ::-1]) and average each head's logits over the two views

wheels = sorted(glob.glob("/kaggle/input/*/*/rsna-knee-wheels/*.whl") + glob.glob("/kaggle/input/rsna-knee-wheels/*.whl"))
PYTAG = f"-cp{sys.version_info.major}{sys.version_info.minor}-"   # the dataset holds cp312 + cp313 builds (Kaggle moved to 3.13 ~2026-10-03); pip rejects the
wheels = [w for w in wheels if PYTAG in os.path.basename(w) or "-py3-none-any" in w]   # whole install if any wheel does not match the interpreter
if wheels and SHARD is None:                         # shard workers reuse the coordinator's install (concurrent pip installs could race)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps"] + wheels, capture_output=True, text=True)
    log("wheels installed" if r.returncode == 0 else f"wheel install failed: {r.stderr[-300:]}")
import cv2, pydicom, torch, torchvision, importlib.util
cv2.setNumThreads(1)
if SHARD is None: log(f"python {sys.version.split()[0]}, compressed-DICOM codecs importable:", {m: importlib.util.find_spec(m) is not None for m in ("libjpeg", "openjpeg", "gdcm")})
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
import io

ROOT = os.environ.get("RSNA_ROOT") or next((d for d in glob.glob("/kaggle/input/*/rsna-knee-abnormality-detection") + ["/kaggle/input/rsna-knee-abnormality-detection", "/kaggle/input/competitions/rsna-knee-abnormality-detection"]
                                        if os.path.exists(os.path.join(d, "test.csv"))), "/kaggle/input/competitions/rsna-knee-abnormality-detection")   # Kaggle mounts either nested (competitions/...) or flat
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
SLOTS6 = [("Sagittal", 1), ("Sagittal", 0), ("Coronal", 1), ("Coronal", 0), ("Axial", 1), ("Axial", 0)]
NPROC = int(os.environ.get("RSNA_NPROC", 8)); BATCH = 80   # 8 decode workers: decode is storage-LATENCY bound (4 workers: 23.5 min/1532, 8: 14.4; see RESULTS.md)
dev = "cuda" if torch.cuda.is_available() else "cpu"
DEVS = ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])[:int(os.environ.get("RSNA_NGPU", 1))]   # 2x T4 on the box, but a 2nd GPU from threads did not help (RESULTS.md 2026-10-04)
READ_THREADS = 8                                                            # concurrent file reads per series inside each decode worker
DECODE_NICE = os.environ.get("RSNA_DECODE_NICE")                           # decode workers' nice: default 10 (yield the CPU to the GPU-feeding thread),
                                                                            # 0 when every member is a raptor (CoAtNet) member: CPU-saturated, decode-bound (RESULTS 10-10)
MMAP = os.environ.get("RSNA_MMAP", "0") == "1"                              # map DICOM files instead of read() (same bytes, no user-space copy)
STUDY_BATCH = int(os.environ.get("RSNA_STUDY_BATCH", 1))                   # studies per backbone pass; >1 was not faster and shifts fp16 logits ~0.08
GRAPHS = os.environ.get("RSNA_GRAPHS", "0") == "1"                          # CUDA-graph each member forward: 1 launch instead of hundreds
RAPTOR_CL = os.environ.get("RSNA_RAPTOR_CL", "1") == "1"                    # channels_last + cudnn.benchmark for window-bag members
COMPILE = os.environ.get("RSNA_COMPILE", "0") == "1"                        # torch.compile window-bag members (fixed [k_eval,3,res,res] input)
NSHARD = int(os.environ.get("RSNA_NSHARD", 2))                              # studies split over this many single-GPU processes (one per T4)
BLOCKING_SYNC = os.environ.get("RSNA_BLOCKING_SYNC", "1") == "1"            # sleep (not spin) while waiting for each member's forward
SPLIT = os.environ.get("RSNA_SPLIT", "test")                                # timing harnesses run the full pipeline on train studies


def find(slug, name):
    """Locate <name> inside the mounted output of kernel <slug> (env override RSNA_<NAME> for local tests)."""
    # Kaggle lowercases kernel slugs when mounting, so try the lowercase spelling too (rsna-knee-fhead-eb0L2fin -> ...eb0l2fin).
    hits = sorted({h for s in {slug, slug.lower()} for pat in (f"/kaggle/input/*/*/{s}/{name}", f"/kaggle/input/{s}/{name}",
                                                              os.path.join(os.environ.get("RSNA_LOCAL", "/nonexistent"), s, name)) for h in glob.glob(pat)})
    assert hits, f"{name} not found for {slug}"
    return hits[0]


def geometry_key(g):
    """(resize, crop, depth, crop_mm) reproducing how the member's TRAINING cache was built (preprocess.py):
    v1 192/32: resize 192 | v2 256/40: resize 320 + centre crop 256 | v3 256/48 and v4 384/32: 150 mm physical crop
    (PixelSpacing) + resize. Before 2026-09-25 v3/v4 members were wrongly decoded the v2 way (see RESULTS.md)."""
    side, depth = int(g.get("cache_side", 192)), int(g.get("cache_depth", 32))
    if g.get("cache") == "v5": return (side, -1, depth, 140)    # crop -1 marks the v5 reader (fastread_pub study_lut, 140 mm, 96 slices)
    cropmm = int(g.get("cropmm", 150 if (side, depth) in ((256, 48), (384, 32)) else 0))
    if cropmm: return (side, 0, depth, cropmm)
    resize, crop = (320, 256) if side == 256 else (side, 0)
    return (resize, crop, depth, 0)


def mm_crop(arr, sp, cropmm):
    """Centre crop a fixed physical field of view using PixelSpacing; zero-pad if the FOV is smaller (== preprocess.mm_crop)."""
    if not cropmm or not sp: return arr
    ch, cw = int(round(cropmm / float(sp[0]))), int(round(cropmm / float(sp[1])))
    h, w = arr.shape; ph, pw = max(0, ch - h), max(0, cw - w)
    if ph or pw: arr = np.pad(arr, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
    h, w = arr.shape; y0, x0 = (h - ch) // 2, (w - cw) // 2
    return arr[y0:y0 + ch, x0:x0 + cw]


def resize_like_pre(arr, n):
    """== preprocess.resize (used on the mm-cropped path): INTER_AREA when shrinking, INTER_LINEAR when enlarging."""
    if arr.shape == (n, n): return arr
    return cv2.resize(arr, (n, n), interpolation=cv2.INTER_AREA if min(arr.shape) >= n else cv2.INTER_LINEAR)


# ---------------------------------------------------------------- members
# A member is either a WNN head on frozen features  {"feats": <feats kernel>, "head": <head kernel>, "w": ...}
# or the fine-tuned CNN's own classifier            {"ft": <ft kernel>, "w": ...}  (reference; uses finetune_full.pt)
TIMM = {"coatnet2": "coatnet_rmlp_2_rw_224", "coatnet1": "coatnet_rmlp_1_rw2_224"}   # name -> timm architecture (offline: weights come from the member)


def build_backbone(arch, wpath, img_size=256):
    """torchvision backbone with its classifier removed EXACTLY as in training (scripts/train_local.py strip_classifier / finetune.py:
    resnets lose fc, effnets their final Linear, convnext keeps LayerNorm2d + Flatten), weights loaded strictly; keys the stripped
    model does not have (e.g. an ImageNet fc in a feats kernel's checkpoint) are ignored. timm archs (TIMM) are built at the cache side
    exactly as scripts/train_local.make_backbone does (num_classes=0 -> pooled features)."""
    if arch in TIMM:
        import timm
        net = timm.create_model(TIMM[arch], pretrained=False, num_classes=0, img_size=img_size)
        net.load_state_dict(torch.load(wpath, map_location="cpu"), strict=True)
        return net
    net = {"resnet18": torchvision.models.resnet18, "resnet34": torchvision.models.resnet34, "resnet50": torchvision.models.resnet50,
           "radr50": torchvision.models.resnet50, "effb0": torchvision.models.efficientnet_b0,
           "effv2s": torchvision.models.efficientnet_v2_s, "convnext_t": torchvision.models.convnext_tiny}[arch](weights=None)
    if hasattr(net, "fc"): net.fc = torch.nn.Identity()
    elif isinstance(net.classifier, torch.nn.Sequential) and isinstance(net.classifier[-1], torch.nn.Linear): net.classifier[-1] = torch.nn.Identity()
    else: net.classifier = torch.nn.Identity()
    keep = set(net.state_dict()); net.load_state_dict({k: v for k, v in torch.load(wpath, map_location="cpu").items() if k in keep}, strict=True)
    return net


def study_list():
    lst = os.environ.get("RSNA_STUDY_LIST")
    return open(lst).read().split() if lst else pd.read_csv(os.path.join(ROOT, "test.csv"))["StudyInstanceUID"].tolist()


def write_submission(L, SW, studies):
    """Blend: z-score each stream over ALL studies, weighted mean, sigmoid."""
    def z(A): return (A - A.mean(0)) / (A.std(0) + 1e-6) if len(A) > 1 else A
    E = sum(w * z(np.stack([L[s].get(st, np.zeros(12)) for st in studies])) for s, w in SW.items()) / sum(SW.values())
    sub = pd.DataFrame(1 / (1 + np.exp(-E)), columns=LABELS); sub.insert(0, "StudyInstanceUID", studies)
    sub.to_csv("submission.csv", index=False)
    log("wrote submission.csv", sub.shape); print(sub.head(3).to_string())


# ---------------------------------------------------------------- coordinator: one process per GPU, each on its own share of the studies
# A process per T4 runs ALL members on studies[i::NSHARD] with NPROC/NSHARD decode workers and returns its raw per-study logits;
# the blend (z-score over all studies) happens here, so the output equals the single-process run. Separate processes, not threads:
# one Python thread feeding two GPUs was GIL/CPU-starved (RESULTS.md 2026-10-04). Any worker failure -> single-process fallback below.
if __name__ == "__main__" and SHARD is None and NSHARD > 1 and torch.cuda.device_count() >= NSHARD and os.path.isfile(sys.argv[0]):
    import pickle, tempfile
    tmp = tempfile.mkdtemp(prefix="rsna_shards_"); outs = [os.path.join(tmp, f"shard{i}.pkl") for i in range(NSHARD)]
    log(f"coordinator: {NSHARD} single-GPU shard processes x {max(1, NPROC // NSHARD)} decode workers")
    procs = [subprocess.Popen([sys.executable, os.path.abspath(sys.argv[0])],
                              env={**os.environ, "RSNA_SHARD": str(i), "RSNA_NSHARD": str(NSHARD), "CUDA_VISIBLE_DEVICES": str(i),
                                   "RSNA_NPROC": str(max(1, NPROC // NSHARD)), "RSNA_SHARD_OUT": outs[i]}) for i in range(NSHARD)]
    rcs = [p.wait() for p in procs]
    if all(rc == 0 for rc in rcs) and all(os.path.exists(o) for o in outs):
        parts = [pickle.load(open(o, "rb")) for o in outs]; SW = parts[0]["SW"]
        L = {s: {k: v for p in parts for k, v in p["L"][s].items()} for s in SW}
        write_submission(L, SW, study_list())
        sys.exit(0)
    log(f"shard workers failed (exit codes {rcs}) -> single-process fallback")


M = []
for mem in MEMBERS:
    has_cnn, has_wnn = "ft" in mem, "head" in mem      # a member may carry BOTH; then one forward pass feeds both heads
    z = np.load(find(mem["head"], "head.npz")) if has_wnn else None
    if has_cnn:
        g = json.load(open(find(mem["ft"], "geometry.json"))); cfg = dict(pool="meanmax", depth=int(g.get("depth", g.get("k_eval", 16))), geometry=g)
        wpath = find(mem["ft"], f"{g['arch']}ft_imagenet.pt"); bbname = f"{g['arch']}ft"
        full = torch.load(find(mem["ft"], "finetune_full.pt"), map_location="cpu")
    else:
        cfg = json.loads(str(z["config"])); g = cfg.get("geometry") or {}
        wpath = find(mem["feats"], "*_imagenet.pt")      # feats kernels save their backbone as <backbone>_imagenet.pt
        bbname = os.path.basename(wpath).split("_")[0]
    arch = bbname[:-2] if bbname.endswith("ft") else bbname
    net = build_backbone(arch, wpath, int(g.get("res", 256))).to(dev).eval()
    if dev == "cuda": net = net.half()
    CL = RAPTOR_CL and g.get("mode") == "raptor" and dev == "cuda"     # channels_last + cudnn autotune for window-bag (CoAtNet) members
    if CL: net = net.to(memory_format=torch.channels_last); torch.backends.cudnn.benchmark = True
    d = dict(name=mem.get("ft") or mem.get("head"), arch=arch, net=net, geo=geometry_key(g), res=int(g.get("res", 224)),
             depth=KEVAL if KEVAL and g.get("mode") == "raptor" else int(cfg.get("depth", 16)), triplet=bool(g.get("triplet", False)), span=(float(g.get("span_lo", 0.0)), float(g.get("span_hi", 1.0))),
             slots=list(g.get("slots", [0, 2, 4, 1, 3])), pool=cfg["pool"], raptor=g.get("mode") == "raptor", cl=CL,
             crop=float(g.get("crop", 1.0)), norm=g.get("norm", "none"),
             w_cnn=float(mem.get("w_cnn", mem.get("w", 0.0))) if has_cnn else 0.0,
             w_wnn=float(mem.get("w_wnn", mem.get("w", 0.0))) if has_wnn else 0.0)
    if has_cnn:    # head = Sequential(Dropout, Linear) from finetune.py
        if "head.att.0.weight" in full:            # per-label attention MIL head (train_local.AttnHead) over all slots x depth windows
            d["attn"] = {k[5:]: v.float().numpy() for k, v in full.items() if k.startswith("head.")}
        else:
            d["hw"] = full["head.1.weight"].float().numpy(); d["hb"] = full["head.1.bias"].float().numpy()
    if has_wnn:
        mapping = z["mapping"]; n = mapping.shape[1]
        d.update(qs=z["qs"], mapping=mapping, weights=(1 << np.arange(n)[::-1]).astype(np.int64), table=z["table"].astype(np.float32), bias=z["bias"].astype(np.float32))
    M.append(d)
    log(f"member {d['name']}: backbone {bbname} ({wpath}), heads {'CNN' if has_cnn else ''}{'+' if has_cnn and has_wnn else ''}{'WNN' if has_wnn else ''}, "
        f"geometry {d['geo']}, res {d['res']}, depth {d['depth']}, w_cnn {d['w_cnn']} w_wnn {d['w_wnn']}")
GEOS = sorted({m["geo"] for m in M if m["geo"][1] != -1}); NEED_SLOTS = sorted({s for m in M if m["geo"][1] != -1 for s in m["slots"]})
GEOS5 = sorted({m["geo"] for m in M if m["geo"][1] == -1})       # v5 members: decoded by the vendored public reader, not read_series
_FR = None
def fastread():
    global _FR
    if _FR is None:
        import types
        _FR = types.ModuleType("fastread_pub"); exec(compile(FASTREAD_SRC, "fastread_pub.py", "exec"), _FR.__dict__)
    return _FR
SLOTS_V5 = [("Sagittal", 1, 26), ("Sagittal", 0, 22), ("Coronal", 1, 18), ("Coronal", 0, 12), ("Axial", -1, 18)]   # == preprocess_v5.py
_V5B = {}
DECODE_NICE = int(DECODE_NICE) if DECODE_NICE is not None else (0 if M and all(m["raptor"] for m in M) else 10)
COST = {"coatnet2": 500, "effb0": 71, "convnext_t": 128, "effv2s": 160, "resnet18": 50, "resnet34": 80, "resnet50": 120, "radr50": 120}
LOAD = {d: 0.0 for d in DEVS}
for m in sorted(M, key=lambda m: -COST.get(m["arch"], 100)):   # greedy longest-first onto the least-loaded device
    m["dev"] = min(LOAD, key=LOAD.get); LOAD[m["dev"]] += COST.get(m["arch"], 100); m["net"] = m["net"].to(m["dev"])
NORM = {}
for d in DEVS:
    mu = torch.tensor([0.485, 0.456, 0.406], device=d).view(1, 3, 1, 1); sd = torch.tensor([0.229, 0.224, 0.225], device=d).view(1, 3, 1, 1)
    NORM[d] = (mu.half(), sd.half()) if d.startswith("cuda") else (mu, sd)
def make_graphed(net, shape, d):
    """Capture net's eval forward for a fixed fp16 input shape as a CUDA graph on device d; inputs of any other shape run eagerly.
    Same kernels as the eager forward -> same outputs, but one launch per forward (the eager forward is CPU/launch-bound when the
    decode workers saturate the 4 vCPUs)."""
    if not d.startswith("cuda"): return net
    static_in = torch.zeros(shape, dtype=torch.half, device=d)
    with torch.cuda.device(d), torch.no_grad():
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3): net(static_in)
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): static_out = net(static_in)
    def fwd(x):
        if x.shape != static_in.shape: return net(x)
        with torch.cuda.device(d):
            static_in.copy_(x); g.replay(); return static_out.clone()
    return fwd


def graph_member(m):
    n = m["depth"] if m["raptor"] else len(m["slots"]) * m["depth"]
    m["fwd"] = make_graphed(m["net"], (min(BATCH, n), 3, m["res"], m["res"]), m["dev"]) if GRAPHS else m["net"]
    if COMPILE and m["raptor"] and m["dev"].startswith("cuda"):
        t0 = time.time(); m["fwd"] = torch.compile(m["net"], dynamic=False)
        with torch.no_grad():                           # compile + autotune now, not inside the timed loop
            x = torch.zeros((n, 3, m["res"], m["res"]), dtype=torch.half, device=m["dev"])
            m["fwd"](x.contiguous(memory_format=torch.channels_last) if m["cl"] else x)
        log(f"compiled {m['name']} in {time.time() - t0:.0f}s")


for m in M: graph_member(m)
log("devices", DEVS, "member placement", {m["name"]: m["dev"] for m in M}, "est. load ms/study", LOAD, "cuda graphs", GRAPHS)
log("geometries", GEOS, "slots decoded", NEED_SLOTS, "v5 geometries", GEOS5)


def slice_index(DC, depth, triplet, span):
    """Same rule as finetune.py (eval path) and extract_feats.py: [depth] or [depth, 3] for adjacent-slice triplets."""
    zs = np.round(np.linspace(span[0] * (DC - 1), span[1] * (DC - 1), depth)).astype(int)
    return np.clip(np.stack([zs - 1, zs, zs + 1], 1), 0, DC - 1) if triplet else zs


def raptor_windows(vols, slots, k):
    """scripts/train_raptor.py eval rule: valid centres = (slot, c) for non-empty slots (in member slot order), 1 <= c <= D-2;
    k evenly spaced picks over that list (padded with the last one); returns [k, 3, S, S] uint8 adjacent-slice triplets."""
    D = vols.shape[1]; cs = [(s, c) for s in slots if vols[s].any() for c in range(1, D - 1)] or [(slots[0], 1)]
    if len(cs) > k: cs = [cs[i] for i in np.round(np.linspace(0, len(cs) - 1, k)).astype(int)]
    cs = cs + [cs[-1]] * (k - len(cs))
    return np.stack([vols[s, c - 1:c + 2] for s, c in cs])


def member_logits_multi(m, vols_list):
    """K studies at once: their images go through ONE batched backbone pass (K x fewer kernel launches per study, which matters
    when the decode workers saturate the 4 vCPUs); pooling and both heads are applied per study exactly as before.
    vols_list: [vols] with vols = [n_slots_total, D, S, S] uint8 in cache slot order for m's geometry. Returns [out] per study,
    out = [(stream, weight, 12 logits)] for each head this member carries."""
    with torch.no_grad():
        d = m["dev"]; mean, std = NORM[d]; xs = []
        for vols in vols_list:
            D, S = vols.shape[1], vols.shape[2]
            if m["raptor"]: xs.append(raptor_windows(vols, m["slots"], m["depth"])); continue
            zs = slice_index(D, m["depth"], m["triplet"], m["span"]); CH = 3 if m["triplet"] else 1
            xs.append(np.ascontiguousarray(vols[m["slots"]][:, zs]).reshape(-1, CH, S, S))
        x = torch.from_numpy(np.concatenate(xs) if len(xs) > 1 else xs[0]).to(d)
        x = (x.half() if d.startswith("cuda") else x.float()).div_(255)
        if m["raptor"] and m["crop"] < 1:               # == scripts/train_raptor.prep: central crop, resize, ImageNet norm (or [0,1])
            c = int(round(S * m["crop"])); o = (S - c) // 2; x = x[..., o:o + c, o:o + c]; S = c
        if S != m["res"]: x = torch.nn.functional.interpolate(x, size=(m["res"], m["res"]), mode="bilinear", align_corners=False)
        if not m["raptor"]: x = ((x if m["triplet"] else x.expand(-1, 3, -1, -1)) - mean) / std
        elif m["norm"] == "imagenet": x = (x - mean) / std
        if m["cl"]: x = x.contiguous(memory_format=torch.channels_last)
        views = [x, x.flip(-1)] if FLIP else [x]
        chunk = BATCH * len(vols_list)
        fs = [torch.cat([m.get("fwd", m["net"])(xv[a:a + chunk]) for a in range(0, xv.shape[0], chunk)]).float() for xv in views]
        if BLOCKING_SYNC and d.startswith("cuda"):      # wait for the GPU asleep: .cpu() alone SPIN-waits (CUDA's default with fewer
            ev = torch.cuda.Event(blocking=True); ev.record(torch.cuda.current_stream(d)); ev.synchronize()   # contexts than CPUs), burning the 4 vCPUs the decoders need
        fs = [f.reshape(len(vols_list), 1 if m["raptor"] else len(m["slots"]), m["depth"], -1).cpu().numpy() for f in fs]   # raptor: [1, K, C] bag
    def pooled(f):
        if m["pool"] == "meanmaxstd": return np.concatenate([f.mean(1), f.max(1), f.std(1)], -1).reshape(-1)
        if m["pool"] == "meanmax": return np.concatenate([f.mean(1), f.max(1)], -1).reshape(-1)
        return f.mean(1).reshape(-1)
    def attn(f):                                        # == train_local.AttnHead.forward (eval: dropout off), f: [slots, depth, C]
        A = m["attn"]; h = f.reshape(-1, f.shape[-1]).astype(np.float32)
        mu = h.mean(-1, keepdims=True); var = h.var(-1, keepdims=True)
        h = (h - mu) / np.sqrt(var + 1e-5) * A["norm.weight"] + A["norm.bias"]
        a = np.tanh(h @ A["att.0.weight"].T + A["att.0.bias"]) @ A["att.3.weight"].T + A["att.3.bias"]   # [K, 12]
        a = np.exp(a - a.max(0)); a /= a.sum(0)
        return ((a.T @ h) * A["clsW"]).sum(-1) + A["clsb"]
    def wnn(v):
        bits = (v[:, None] > m["qs"].T).reshape(-1)
        addr = (bits[m["mapping"]].astype(np.int64) * m["weights"]).sum(-1)
        return m["table"][np.arange(len(addr)), addr].mean(0) + m["bias"]
    outs = []
    for j in range(len(vols_list)):
        vs = [pooled(f[j]) for f in fs]
        out = []                                        # each head is applied per view, then its logits are averaged (the WNN head is non-linear)
        if m["w_cnn"] > 0:                              # the fine-tuned CNN's own classifier (dropout is a no-op at eval)
            if "attn" in m: out.append((m["name"] + "|cnn", m["w_cnn"], np.mean([attn(f[j]) for f in fs], 0)))
            else: out.append((m["name"] + "|cnn", m["w_cnn"], np.mean([m["hw"] @ v + m["hb"] for v in vs], 0)))
        if m["w_wnn"] > 0:                              # weightless tuple head on the SAME pooled vector(s) -> ~0 extra runtime
            out.append((m["name"] + "|wnn", m["w_wnn"], np.mean([wnn(v) for v in vs], 0)))
        outs.append(out)
    return outs


def member_logits(m, vols):
    return member_logits_multi(m, [vols])[0]


# ---------------------------------------------------------------- preprocessing (preprocess.py, all geometries from one decode)
def _read_bytes(f):
    try:
        with open(f, "rb") as fh:
            if MMAP:
                import mmap
                return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)   # bytes-like; fast_slice and np.frombuffer read it in place
            return fh.read()
    except Exception: return None


# ---- exact fast slice decoder (RSNA_FASTREAD, default on). Header walker after the public 0.945 notebook's reader (nartaa /
# dreaddevelopment, .work/pubnb): explicit/implicit VR LE elements are walked up to Pixel Data and only the tags read_series uses
# are kept; uncompressed 16-bit single-frame monochrome pixels come straight from np.frombuffer with pydicom>=3's unused-bit
# correction. It must return EXACTLY what the pydicom path below returns (pos, instance, float32 pixels after our slope/intercept,
# PixelSpacing); anything else (other transfer syntax, modality LUT, odd lengths, unparseable DS/IS, missing tags, trailing data)
# returns None and the slice takes the pydicom path on the same bytes.
import re, struct
FASTREAD = os.environ.get("RSNA_FASTREAD", "1") == "1"
_EXT_VR = frozenset((b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"SV", b"UC", b"UN", b"UR", b"UT", b"UV"))
_STD_VR = frozenset((b"AE", b"AS", b"AT", b"CS", b"DA", b"DS", b"DT", b"FL", b"FD", b"IS", b"LO", b"LT", b"PN", b"SH", b"SL",
                     b"SS", b"ST", b"TM", b"UI", b"UL", b"US"))
T_IN, T_IPP, T_IOP = 0x00200013, 0x00200032, 0x00200037
T_SPP, T_PI, T_NF, T_ROWS, T_COLS = 0x00280002, 0x00280004, 0x00280008, 0x00280010, 0x00280011
T_PS, T_BA, T_BS, T_PR = 0x00280030, 0x00280100, 0x00280101, 0x00280103
T_RI, T_RS, T_MLUT = 0x00281052, 0x00281053, 0x00283000
_WANT_VR = {T_IN: b"IS", T_IPP: b"DS", T_IOP: b"DS", T_SPP: b"US", T_PI: b"CS", T_NF: b"IS", T_ROWS: b"US", T_COLS: b"US",
            T_PS: b"DS", T_BA: b"US", T_BS: b"US", T_PR: b"US", T_RI: b"DS", T_RS: b"DS", T_MLUT: b"SQ"}
_TS_EXPL, _TS_IMPL = "1.2.840.10008.1.2.1", "1.2.840.10008.1.2"
_uH = struct.Struct("<H").unpack_from; _uI = struct.Struct("<I").unpack_from; _uHH = struct.Struct("<HH").unpack_from
_NUM = re.compile(r"[ \t]*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[ \t]*\Z")
_INT = re.compile(r"[ \t]*[+-]?\d+[ \t]*\Z")
_PYDICOM3 = int(pydicom.__version__.split(".")[0]) >= 3


def _scan(buf):
    """{tag: raw bytes} of the wanted tags + (ts, pixel offset, pixel length), or None for anything unusual."""
    n = len(buf)
    if n < 140 or buf[128:132] != b"DICM": return None
    pos, ts = 132, None
    while pos + 8 <= n:                                 # file meta group: always explicit VR LE
        grp, el = _uHH(buf, pos)
        if grp != 2: break
        vr = buf[pos + 4:pos + 6]
        if vr in _EXT_VR: ln = _uI(buf, pos + 8)[0]; vpos = pos + 12
        elif vr in _STD_VR: ln = _uH(buf, pos + 6)[0]; vpos = pos + 8
        else: return None
        if ln == 0xFFFFFFFF or vpos + ln > n: return None
        if el == 0x0010: ts = bytes(buf[vpos:vpos + ln]).decode("latin-1").rstrip("\x00 ")
        pos = vpos + ln
    if ts not in (_TS_EXPL, _TS_IMPL): return None
    implicit = ts == _TS_IMPL; vals = {}; last = -1
    while pos + 8 <= n:
        grp, el = _uHH(buf, pos); tag = (grp << 16) | el
        if tag <= last: return None
        last = tag
        if implicit: ln = _uI(buf, pos + 4)[0]; vpos = pos + 8; vr = None
        else:
            vr = buf[pos + 4:pos + 6]
            if vr in _EXT_VR:
                if pos + 12 > n: return None
                ln = _uI(buf, pos + 8)[0]; vpos = pos + 12
            elif vr in _STD_VR: ln = _uH(buf, pos + 6)[0]; vpos = pos + 8
            else: return None
        if tag >= 0x7FE00008:
            return (vals, vpos, ln) if tag == 0x7FE00010 else None
        if ln == 0xFFFFFFFF or vpos + ln > n: return None
        if tag in _WANT_VR:
            if vr is not None and vr != _WANT_VR[tag]: return None
            vals[tag] = bytes(buf[vpos:vpos + ln])
        pos = vpos + ln
    return None


def _strs(raw):
    s = raw.decode("latin-1").rstrip()
    if s and s[-1] in " \x00": s = s[:-1]
    return s.split("\\") if s else []


def _dsl(raw):
    if raw is None: return None
    out = []
    for p in _strs(raw):
        if not _NUM.match(p): return None
        out.append(float(p))
    return out or None


def _us(raw): return _uH(raw, 0)[0] if raw is not None and len(raw) == 2 else None


def fast_slice(raw):
    """(pos, instance, float32 pixels, [spacing]) exactly as read_series' pydicom path, or None."""
    sc = _scan(raw)
    if sc is None: return None
    v, poff, plen = sc
    if T_MLUT in v: return None
    iop, ipp, ps = _dsl(v.get(T_IOP)), _dsl(v.get(T_IPP)), _dsl(v.get(T_PS))
    if iop is None or ipp is None or ps is None or len(iop) != 6 or len(ipp) != 3 or len(ps) != 2: return None
    ins = v.get(T_IN)
    if ins is None: return None
    ins = _strs(ins)
    if len(ins) != 1 or not _INT.match(ins[0]): return None
    spp, rows, cols, ba, bs, pr = (_us(v.get(t)) for t in (T_SPP, T_ROWS, T_COLS, T_BA, T_BS, T_PR))
    if spp != 1 or ba != 16 or pr not in (0, 1) or not rows or not cols or bs is None or not 1 <= bs <= 16: return None
    if T_NF in v and _strs(v[T_NF]) != ["1"]: return None
    pi = v.get(T_PI)
    if pi is None or pi.decode("latin-1").rstrip(" \x00") not in ("MONOCHROME1", "MONOCHROME2"): return None
    npx = rows * cols
    if plen != 2 * npx or poff + 2 * npx != len(raw): return None
    slope, inter = 1.0, 0.0
    for t, d in ((T_RS, 1.0), (T_RI, 0.0)):
        if t in v:
            x = _dsl(v[t])
            if x is None or len(x) != 1: return None
            if t == T_RS: slope = float(x[0] or 1)      # == float(getattr(ds, "RescaleSlope", 1) or 1)
            else: inter = float(x[0] or 0)
    a = np.frombuffer(raw, dtype="<u2" if pr == 0 else "<i2", count=npx, offset=poff).reshape(rows, cols)
    if _PYDICOM3 and bs < 16:                           # pydicom>=3 masks (unsigned) / sign-extends (signed) above Bits Stored
        a = a.copy(); sh = 16 - bs; np.left_shift(a, sh, out=a); np.right_shift(a, sh, out=a)
    arr = a.astype(np.float32)
    if slope != 1 or inter != 0: arr = arr * slope + inter
    r, c = np.array(iop[:3], float), np.array(iop[3:], float)
    return float(np.dot(np.array(ipp, float), np.cross(r, c))), int(ins[0]), arr, ps


FASTPCT = os.environ.get("RSNA_FASTPCT", "1") == "1"; FASTNORM = os.environ.get("RSNA_FASTNORM", "1") == "1"


def _pct_exact(vol, q=(0.5, 99.5)):
    """np.percentile(vol, q) (method 'linear') via ONE in-place partition of vol's flat view (vol is consumed!): numpy's own
    index/gamma/_lerp arithmetic (numpy/lib/_function_base_impl.py, unchanged 1.22..2.x), after the public reader's
    _lerp_percentile. Saves np.percentile's copy + its 4-kth partition on the full float volume. Guarded by _pct_selftest()."""
    x = vol.reshape(-1); n = x.size
    virtual = (n - 1) * np.true_divide(np.asarray(q, dtype=float), 100)
    prev = np.floor(virtual); nxt = prev + 1
    above = virtual >= n - 1; prev[above] = -1; nxt[above] = -1
    prev = prev.astype(np.intp); nxt = nxt.astype(np.intp)
    gamma = np.asanyarray(virtual - prev, dtype=virtual.dtype)
    kth = sorted({int(i) % n for i in np.concatenate([prev, nxt])}); x.partition(kth)
    a = np.array([x[int(i) % n] for i in prev], dtype=x.dtype); b = np.array([x[int(i) % n] for i in nxt], dtype=x.dtype)
    diff = b - a; res = np.add(a, diff * gamma)
    np.subtract(b, diff * (1 - gamma), out=res, where=gamma >= 0.5, casting="unsafe", dtype=type(res.dtype))
    return res


def _pct_selftest():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 7, 199, 4096, 65536 + 13):
        for kind in range(3):
            v = (rng.normal(size=n) * 300 + 50).astype(np.float32) if kind == 0 else rng.integers(0, 40, n).astype(np.float32) if kind == 1 else np.full(n, 3.25, np.float32)
            ref = np.percentile(v, [0.5, 99.5]); got = _pct_exact(v.copy())
            if ref.dtype != got.dtype or not np.array_equal(ref, got): return False
    return True


if FASTPCT and not _pct_selftest():
    FASTPCT = False; print("FASTPCT self-test FAILED -> np.percentile", flush=True)


def read_series(sdir):
    files = sorted(glob.glob(os.path.join(sdir, "*.dcm")))
    with ThreadPoolExecutor(READ_THREADS) as ex: raws = list(ex.map(_read_bytes, files))   # overlap the cold-read latency
    slices, bad = [], 0
    for f, raw in zip(files, raws):
        fs_ = fast_slice(raw) if FASTREAD and raw is not None else None
        if fs_ is not None: slices.append(fs_); continue
        try:
            ds = pydicom.dcmread(io.BytesIO(raw if isinstance(raw, bytes) else bytes(raw)))
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0] if arr.shape[-1] in (3, 4) else arr[0]
            slope = float(getattr(ds, "RescaleSlope", 1) or 1); inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
            if slope != 1 or inter != 0: arr = arr * slope + inter
            iop = getattr(ds, "ImageOrientationPatient", None); ipp = getattr(ds, "ImagePositionPatient", None)
            pos = None
            if iop is not None and ipp is not None and len(iop) == 6 and len(ipp) == 3:
                r, c = np.array(iop[:3], float), np.array(iop[3:], float)
                pos = float(np.dot(np.array(ipp, float), np.cross(r, c)))
            inst = getattr(ds, "InstanceNumber", None)
            slices.append((pos, int(inst) if inst is not None else len(slices), arr, getattr(ds, "PixelSpacing", None)))
        except Exception:
            bad += 1
    if not slices:
        raise RuntimeError(f"no readable slices in {sdir} ({bad} bad)")
    if all(s[0] is not None for s in slices): slices.sort(key=lambda s: (s[0], s[1]))
    else: slices.sort(key=lambda s: s[1])
    out = {}
    for (resize, crop, D, cropmm) in GEOS:
        if cropmm: imgs = [resize_like_pre(mm_crop(s[2], s[3], cropmm), resize) for s in slices]
        else: imgs = [cv2.resize(s[2], (resize, resize), interpolation=cv2.INTER_AREA) if s[2].shape != (resize, resize) else s[2] for s in slices]
        vol = np.stack(imgs).astype(np.float32)
        if crop:
            o = (resize - crop) // 2; vol = vol[:, o:o + crop, o:o + crop]
        nn_ = vol.shape[0]; idx = np.clip(np.round(np.linspace(0, nn_ - 1, D)).astype(int), 0, nn_ - 1)
        sel = vol[idx]                                  # fancy index = copy, taken BEFORE _pct_exact scrambles vol in place
        if FASTPCT and vol.flags.c_contiguous and vol.dtype == np.float32: lo, hi = _pct_exact(vol)
        else: lo, hi = np.percentile(vol, [0.5, 99.5])
        if hi <= lo: hi = lo + 1
        if FASTNORM:                                    # the same element-wise ops IN PLACE in the dtype numpy picks for (sel - lo)
            t = sel.astype((sel.flat[:1] - lo).dtype, copy=False)    # (float64 under numpy 2 / NEP 50): identical values, ~1/3 the memory traffic
            np.subtract(t, lo, out=t); np.divide(t, hi - lo, out=t); np.clip(t, 0, 1, out=t); np.multiply(t, 255, out=t)
            out[(resize, crop, D, cropmm)] = t.astype(np.uint8)
        else: out[(resize, crop, D, cropmm)] = (np.clip((sel - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return out


def _maxrss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _decode_worker_init():
    try: os.nice(DECODE_NICE)
    except Exception: pass


def study_volumes(args):
    study, rows, split = args
    vols = {(r_, c_, D, mm): np.zeros((max(NEED_SLOTS) + 1, D, c_ or r_, c_ or r_), np.uint8) for (r_, c_, D, mm) in GEOS}
    for g5 in GEOS5:                                    # == kaggle/preprocess/preprocess_v5.py (same builder, same arguments)
        if g5 not in _V5B: _V5B[g5] = fastread().make_builder("study_lut", g5[0], SLOTS_V5, hdr_threads=32, px_threads=16)
        try: v5, _ = _V5B[g5](study, {study: rows}, os.path.join(ROOT, f"{split}_series"))
        except Exception as e:
            print("v5 study failed", study[-12:], str(e)[:80], flush=True); v5 = np.zeros((g5[2], g5[0], g5[0]), np.uint8)
        vols[g5] = v5[None]
    for k in NEED_SLOTS:
        plane, fs = SLOTS6[k]
        cands = [r for r in rows if r["Anatomical_Plane"] == plane and int(r["Fluid_Sensitive"]) == fs]
        counts = []
        for r in cands:
            sdir = os.path.join(ROOT, f"{split}_series", study, r["SeriesInstanceUID"])
            try: nf = len(os.listdir(sdir))
            except Exception: nf = 0
            counts.append((-nf, r["SeriesInstanceUID"], sdir))
        counts.sort()
        for _, suid, sdir in counts:
            try:
                for gk, v in read_series(sdir).items(): vols[gk][k] = v
                break
            except Exception as e:
                print("series failed", study[-12:], suid[-12:], str(e)[:80], flush=True)
    return study, vols


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    split = SPLIT
    ts = pd.read_csv(os.path.join(ROOT, f"{split}_series.csv"))
    groups = {s: g.to_dict("records") for s, g in ts.groupby("StudyInstanceUID")}
    SW = {}                                             # stream name -> blend weight (a member contributes 1 or 2 streams)
    for m in M:
        if m["w_cnn"] > 0: SW[m["name"] + "|cnn"] = m["w_cnn"]
        if m["w_wnn"] > 0: SW[m["name"] + "|wnn"] = m["w_wnn"]
    studies = study_list()
    if SHARD is not None: studies = studies[int(SHARD)::NSHARD]
    log(f"{len(studies)} {split} studies, {len(M)} members, {len(SW)} streams {SW}")
    L = {s: {} for s in SW}
    BY_DEV = {}
    for m in M: BY_DEV.setdefault(m["dev"], []).append(m)
    gex = ThreadPoolExecutor(len(BY_DEV)) if len(BY_DEV) > 1 else None
    buf = []; TFLUSH = [0.0, time.time()]             # seconds inside member forwards+heads vs shard wall (GPU- or decode-bound?)
    def flush():
        if not buf: return
        _t = time.time()
        def run_group(ms): return [(m, member_logits_multi(m, [v[m["geo"]] for _, v in buf])) for m in ms]
        outs = list(gex.map(run_group, BY_DEV.values())) if gex else [run_group(ms) for ms in BY_DEV.values()]
        for grp in outs:
            for m, per_study in grp:
                for (st, _), o in zip(buf, per_study):
                    for sname, _, lg in o: L[sname][st] = lg
        buf.clear(); TFLUSH[0] += time.time() - _t
    # BOUNDED decode-ahead: imap_unordered has no backpressure, and once decode outran the members (8 workers, 2026-10-04) decoded
    # studies (~29 MB each) piled up in RAM -> mix6f's full-test scoring run died (~16 GB backlog on a 31 GB box) while every
    # 3-200-study test passed. The task generator now blocks until the main loop has consumed a study: at most MAXQ in flight.
    import threading
    MAXQ = int(os.environ.get("RSNA_MAXQ", 2 * NPROC)); sem = threading.Semaphore(MAXQ) if MAXQ > 0 else None
    def tasks():
        for s in studies:
            if sem: sem.acquire()
            yield (s, groups.get(s, []), split)
    with Pool(NPROC, initializer=_decode_worker_init) as pool:
        for i, (study, vols) in enumerate(pool.imap_unordered(study_volumes, tasks(), chunksize=1), 1):
            buf.append((study, vols))
            if len(buf) >= STUDY_BATCH: flush()
            if sem: sem.release()
            if i % 100 == 0 or i == len(studies): log(f"{i}/{len(studies)}, max RSS {_maxrss_gb():.1f} GB, in members {TFLUSH[0]:.0f}s of {time.time() - TFLUSH[1]:.0f}s")
        flush()
    if SHARD is not None:                               # raw logits back to the coordinator, which blends over all studies
        import pickle
        pickle.dump(dict(SW=SW, L=L), open(os.environ["RSNA_SHARD_OUT"], "wb")); log(f"shard done: {len(studies)} studies")
    else:
        write_submission(L, SW, studies)
