"""Local GPU trainer on the zstd per-study cache from scripts/fetch_cache.py (e.g. .work/cache3z).
Mirrors kaggle/feats/finetune.py's data pipeline exactly (5 slots in order [0,2,4,1,3], DEPTH windows over [span_lo, span_hi]
with +-1 slice jitter, adjacent-slice triplets, left-right flip, +-8 px roll, masked BCE on weak labels, same fold/holdgold/final
splits) but with swappable torchvision backbones, bf16 autocast, larger batches, and prediction export for distillation.

usage:
  .work/gpuenv/bin/python scripts/train_local.py --arch effv2s --bench 30            # throughput only, no training
  .work/gpuenv/bin/python scripts/train_local.py --arch effv2s --holdgold --epochs 8 --out .work/runs/v2s_h
Outputs in --out: backbone.pt (torchvision state_dict, classifier stripped), full.pt, head.pt, geometry.json, results.json,
preds.npz (sigmoid predictions for every study in the cache with the final model: studies, P)."""
import argparse, json, os, signal, sys, time
import numpy as np, pandas as pd, zstandard as zstd
import torch, torch.nn as nn, torchvision

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
SLOTS = [0, 2, 4, 1, 3]
ARCHS = {  # name -> (constructor, weights)
    "effb0": (torchvision.models.efficientnet_b0, torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "effb2": (torchvision.models.efficientnet_b2, torchvision.models.EfficientNet_B2_Weights.IMAGENET1K_V1),
    "effv2s": (torchvision.models.efficientnet_v2_s, torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
    "convnext_t": (torchvision.models.convnext_tiny, torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.IMAGENET1K_V2),
    "coatnet2": ("timm", "coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k"),   # the public "Raptor" backbone (ImageNet-12k); built at the cache side
    "coatnet1": ("timm", "coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k"),  # same family, ~half the size (runtime trade-off, 2026-10-15)
}


def make_backbone(arch, pretrained=False, img_size=256):
    """Classifier-free backbone returning [B, C] pooled features. timm entries are built at the cache resolution (CoAtNet's
    MLP relative-position bias works at any grid; the pretrained weights load unchanged)."""
    ctor, w = ARCHS[arch]
    if ctor == "timm":
        import timm
        return timm.create_model(w if pretrained else w.split(".")[0], pretrained=pretrained, num_classes=0, img_size=img_size)
    return strip_classifier(ctor(weights=w if pretrained else None))


class AttnHead(nn.Module):
    """Per-label attention MIL over ALL windows of a study (the public Raptor head): each of the 12 findings learns its own
    softmax weights over the 5 x DEPTH windows, so e.g. ACL can attend to two sagittal slices while OA spreads over coronal ones."""
    def __init__(self, C, n=12, drop=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(C)
        self.att = nn.Sequential(nn.Linear(C, 256), nn.Tanh(), nn.Dropout(drop), nn.Linear(256, n))
        self.clsW = nn.Parameter(torch.zeros(n, C)); self.clsb = nn.Parameter(torch.zeros(n))
        nn.init.trunc_normal_(self.clsW, std=0.02)

    def forward(self, f):                           # f: B, K, C window features
        h = self.norm(f); a = torch.softmax(self.att(h), dim=1)
        return (torch.einsum("bkn,bkc->bnc", a, h) * self.clsW).sum(-1) + self.clsb
T0 = time.time()
def log(*a): print(f"{time.strftime('%H:%M:%S')} [{time.time()-T0:7.0f}s]", *a, flush=True)


def macro_auc(Y, P, W=None):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(Y.shape[1]):
        m = np.ones(len(Y), bool) if W is None else W[:, c] > 0
        y = (Y[m, c] >= 0.5).astype(int)
        if len(np.unique(y)) > 1: aucs.append(roc_auc_score(y, P[m, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def strip_classifier(bb):
    if hasattr(bb, "fc"): bb.fc = nn.Identity()
    elif isinstance(bb.classifier, nn.Sequential) and isinstance(bb.classifier[-1], nn.Linear):
        bb.classifier[-1] = nn.Identity()          # convnext keeps its LayerNorm2d + Flatten; effnets keep only a Dropout
    else: bb.classifier = nn.Identity()
    return bb


class Net(nn.Module):
    def __init__(self, arch, depth, pretrained=True, head="linear", img_size=256):
        super().__init__()
        self.bb = make_backbone(arch, pretrained, img_size)
        with torch.no_grad(): C = self.bb.eval()(torch.zeros(1, 3, img_size, img_size)).shape[-1]
        self.bb.train(); self.depth = depth; self.cl = True; self.head_type = head
        self.head = AttnHead(C) if head == "attn" else nn.Sequential(nn.Dropout(0.3), nn.Linear(len(SLOTS) * 2 * C, 12))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def windows(self, x):                           # x: B,5,DEPTH,3,S,S uint8 -> B,5,DEPTH,C
        B = x.shape[0]
        x = x.reshape(-1, 3, x.shape[-2], x.shape[-1]).float().div_(255)
        x = (x - self.mean) / self.std
        if self.cl: x = x.contiguous(memory_format=torch.channels_last)
        return self.bb(x).float().reshape(B, len(SLOTS), self.depth, -1)

    def features(self, x):
        f = self.windows(x)
        return torch.cat([f.mean(2), f.max(2)[0]], -1).reshape(x.shape[0], -1)

    def forward(self, x):
        if self.head_type == "attn": return self.head(self.windows(x).flatten(1, 2))
        return self.head(self.features(x))


class DS(torch.utils.data.Dataset):
    def __init__(self, root, uids, shape, depth, span, y=None, w=None, train=False, alt_root="", alt_set=frozenset(), alt_p=0.0):
        self.root, self.uids, self.shape, self.y, self.w, self.train = root, uids, shape, y, w, train
        self.alt_root, self.alt_set, self.alt_p = alt_root, alt_set, alt_p   # second-choice series per slot (train-time augmentation only)
        DC = shape[1]; self.DC = DC
        self.zs = np.linspace(span[0] * (DC - 1), span[1] * (DC - 1), depth)

    def __len__(self): return len(self.uids)

    def __getitem__(self, j):
        u = self.uids[j]
        root = self.alt_root if (self.train and u in self.alt_set and np.random.rand() < self.alt_p) else self.root
        raw = zstd.ZstdDecompressor().decompress(open(os.path.join(root, u + ".zst"), "rb").read())
        v = np.frombuffer(raw, np.uint8).reshape(self.shape)[SLOTS]            # 5, DC, S, S
        if self.train:
            zs = np.clip(np.round(self.zs + np.random.uniform(-1, 1)), 0, self.DC - 1).astype(int)
        else:
            zs = np.round(self.zs).astype(int)
        v = v[:, np.clip(np.stack([zs - 1, zs, zs + 1], 1), 0, self.DC - 1)]    # 5, DEPTH, 3, S, S
        if self.train:
            if np.random.rand() < 0.5: v = v[..., ::-1]
            dy, dx = np.random.randint(-8, 9, 2); v = np.roll(v, (dy, dx), axis=(-2, -1))
        x = torch.from_numpy(np.ascontiguousarray(v))
        if self.y is None: return x, torch.zeros(12), torch.zeros(12)
        return x, torch.from_numpy(self.y[j]), torch.from_numpy(self.w[j])


class EpochSampler(torch.utils.data.Sampler):
    """Shuffled order fixed by (seed, epoch), so a resumed epoch can skip exactly the batches it already trained on."""
    def __init__(self, n, seed): self.n, self.seed, self.epoch, self.skip = n, seed, 0, 0
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.skip:].tolist())
    def __len__(self): return self.n - self.skip


INTERRUPTED = 3                                         # exit code after a signal-triggered checkpoint (job scripts stop there)


def _worker_init(_):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)       # a preempted job's SIGTERM is for the main process (checkpoint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=".work/cache3z"); ap.add_argument("--out", default=".work/runs/tmp")
    ap.add_argument("--weak", default="data/labels/weak_labels_avg.csv"); ap.add_argument("--gold", default="data/labels/gold_58.csv")
    ap.add_argument("--arch", default="effb0", choices=list(ARCHS)); ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--span_lo", type=float, default=0.06); ap.add_argument("--span_hi", type=float, default=0.94)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8, help="studies per step (each = 5 slots x DEPTH images)"); ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mask_band", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--holdgold", action="store_true", help="train on all non-gold studies; gold-58 stays a clean held-out metric")
    ap.add_argument("--final", action="store_true", help="train on everything incl. gold (gold metric becomes meaningless)")
    ap.add_argument("--bench", type=int, default=0, help="time N training steps and exit")
    ap.add_argument("--teacher", default="", help="npz (studies, P) of out-of-fold teacher probabilities, from scripts/assemble_oof.py")
    ap.add_argument("--alpha", type=float, default=0.5, help="training target = (1-alpha)*weak + alpha*teacher where the weak label is confident; teacher alone where it is masked")
    ap.add_argument("--alt_cache", default="", help="zstd cache of the second-choice series (e.g. .work/cache3altz); same shape as --cache")
    ap.add_argument("--alt_p", type=float, default=0.0, help="probability a TRAINING sample is read from --alt_cache instead of --cache (finetune.py's --alt_p); eval always uses the primary")
    ap.add_argument("--compile", action="store_true"); ap.add_argument("--no_cl", action="store_true", help="skip channels_last (depthwise-conv nets can be faster without it)")
    ap.add_argument("--grad_ckpt", action="store_true", help="activation checkpointing in the backbone (timm set_grad_checkpointing; CoAtNet-2 OOMs at batch 4 without it)")
    ap.add_argument("--head", default="linear", choices=["linear", "attn"], help="linear = dropout+linear on per-slot mean/max (all our members so far); attn = per-label attention MIL over all windows (AttnHead)")
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "preds.npz")): log(f"{args.out} already finished"); return   # a requeued job that had completed
    # Preemptible (Slurm QOS background): SIGTERM (preemption / scontrol requeue) or SIGUSR1 -> checkpoint at the next
    # optimizer step and exit; a restart resumes from ckpt.pt mid-epoch.
    stop = {"sig": None}
    def on_signal(sig, _): stop["sig"] = signal.Signals(sig).name
    signal.signal(signal.SIGTERM, on_signal); signal.signal(signal.SIGUSR1, on_signal)
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    torch.manual_seed(args.seed); np.random.seed(args.seed); dev = "cuda"
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    idx = pd.read_csv(os.path.join(args.cache, "index.csv")); studies = idx.StudyInstanceUID.tolist()
    shape = tuple(int(s) for s in idx["shape"].iloc[0].split("x")); sidx = {s: i for i, s in enumerate(studies)}
    weak = pd.read_csv(args.weak).set_index("StudyInstanceUID")[LABELS]; gold = pd.read_csv(args.gold).set_index("StudyInstanceUID")[LABELS]
    weak = weak[weak.index.isin(sidx)]; gold = gold[gold.index.isin(sidx)]
    pool = weak.index[~weak.index.isin(gold.index)]
    Y = weak.loc[pool].values.astype(np.float32); W = (np.abs(Y - 0.5) >= args.mask_band).astype(np.float32)
    fold_of = np.random.default_rng(args.seed).integers(0, args.folds, len(pool))     # same assignment rule as finetune.py
    Yt, Wt = Y, W                                      # training targets; Y/W stay the raw weak labels for evaluation
    if args.teacher:
        z = np.load(args.teacher); T = pd.DataFrame(z["P"], index=z["studies"], columns=LABELS).loc[pool].values.astype(np.float32)
        Yt = np.where(W > 0, (1 - args.alpha) * Y + args.alpha * T, T).astype(np.float32); Wt = np.ones_like(W)
        log(f"distillation: teacher {args.teacher}, alpha {args.alpha}; supervised cells {W.mean():.3f} -> 1.000")
    if args.final:
        tr = list(pool) + list(gold.index); Ytr = np.concatenate([Yt, gold.values.astype(np.float32)]); Wtr = np.concatenate([Wt, np.ones((len(gold), 12), np.float32)]); va = []
    elif args.holdgold:
        tr, Ytr, Wtr, va = list(pool), Yt, Wt, []
    else:
        m = fold_of != args.fold; tr, Ytr, Wtr = list(pool[m]), Yt[m], Wt[m]; va = list(pool[~m]); Yva, Wva = Y[~m], W[~m]
    log(f"{args.arch}: train {len(tr)}  val {len(va)}  gold {len(gold)}  cache {shape}  batch {args.batch}x{args.accum}")

    span = (args.span_lo, args.span_hi)
    alt_set = frozenset()
    if args.alt_p > 0:
        aidx = pd.read_csv(os.path.join(args.alt_cache, "index.csv")); assert aidx["shape"].iloc[0] == idx["shape"].iloc[0], "alt cache shape differs"
        alt_set = frozenset(aidx.StudyInstanceUID); log(f"alt cache {args.alt_cache}: {len(alt_set)} studies, alt_p={args.alt_p}")
    mk = lambda u, y=None, w=None, t=False: DS(args.cache, u, shape, args.depth, span, y, w, t, args.alt_cache, alt_set if t else frozenset(), args.alt_p)
    sampler = EpochSampler(len(tr), args.seed)
    dl_tr = torch.utils.data.DataLoader(mk(tr, Ytr, Wtr, True), batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                                        drop_last=True, pin_memory=True, persistent_workers=True, prefetch_factor=4,
                                        worker_init_fn=_worker_init)
    def loader(u): return torch.utils.data.DataLoader(mk(u), batch_size=args.batch, num_workers=args.workers, pin_memory=True)

    net = Net(args.arch, args.depth, head=args.head, img_size=shape[-1]).to(dev); net.cl = not args.no_cl
    if net.cl: net = net.to(memory_format=torch.channels_last)
    if args.grad_ckpt: net.bb.set_grad_checkpointing(True)
    fwd = torch.compile(net) if args.compile else net
    opt = torch.optim.AdamW([{"params": net.bb.parameters(), "lr": args.lr}, {"params": net.head.parameters(), "lr": args.head_lr}], weight_decay=1e-4)
    steps = max(1, args.epochs * (len(dl_tr) // args.accum))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=steps, pct_start=0.15)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def predict(u):
        net.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, _, _ in loader(u): out.append(torch.sigmoid(fwd(x.to(dev, non_blocking=True)).float()).cpu().numpy())
        net.train(); return np.concatenate(out)

    if args.bench:
        it = iter(dl_tr); n = 0; tdata = 0.0
        for s in range(args.bench + 5):                  # first 5 steps = cuDNN autotune warm-up, not timed
            if s == 5: torch.cuda.synchronize(); t0 = time.time(); n = 0; tdata = 0.0
            t1 = time.time(); x, y, w = next(it); tdata += time.time() - t1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = fwd(x.to(dev, non_blocking=True)); loss = (bce(o.float(), y.to(dev)) * w.to(dev)).sum() / w.to(dev).sum().clamp(min=1)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); n += x.shape[0]
        torch.cuda.synchronize(); dt = time.time() - t0; sps = n / dt
        log(f"BENCH {args.arch}: {sps:.1f} studies/s ({sps*len(SLOTS)*args.depth:.0f} img/s), waiting-on-data {100*tdata/dt:.0f}% of wall, "
            f"peak mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB -> ~{len(tr)/sps/60:.1f} min/epoch on {len(tr)} studies")
        return

    hist, start_ep, done_batches, tot, nb = [], 0, 0, 0.0, 0
    def save_ckpt(ep, batches):
        torch.save(dict(epoch=ep, batches=batches, tot=tot, nb=nb, hist=hist, net=net.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), rng=(torch.get_rng_state(), np.random.get_state())), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
    if os.path.exists(ckpt_path):
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        torch.set_rng_state(c["rng"][0]); np.random.set_state(c["rng"][1])
        hist, start_ep, done_batches = c["hist"], c["epoch"], c["batches"]
        tot, nb = (c["tot"], c["nb"]) if done_batches else (0.0, 0)
        log(f"RESUMED from {ckpt_path}: epoch {start_ep + 1}, {done_batches} batches already done")
    for ep in range(start_ep, args.epochs):
        sampler.epoch, sampler.skip = ep, done_batches * args.batch
        t0 = time.time(); opt.zero_grad(set_to_none=True)
        if not done_batches: tot = nb = 0
        for i, (x, y, w) in enumerate(dl_tr, start=done_batches):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = fwd(x.to(dev, non_blocking=True)); yb, wb = y.to(dev), w.to(dev)
                loss = (bce(o.float(), yb) * wb).sum() / wb.sum().clamp(min=1) / args.accum
            loss.backward(); tot += loss.item() * args.accum; nb += 1
            if (i + 1) % args.accum == 0:
                nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); opt.zero_grad(set_to_none=True)
                if sched.last_epoch < steps - 1: sched.step()
                if stop["sig"]:
                    save_ckpt(ep, i + 1); log(f"{stop['sig']}: checkpointed epoch {ep+1} batch {i+1}, exiting for requeue"); sys.exit(INTERRUPTED)
            if i % 100 == 0: log(f"ep {ep+1} it {i}/{done_batches + len(dl_tr)} loss {tot/max(nb,1):.4f}")
        rec = dict(epoch=ep + 1, loss=round(tot / max(nb, 1), 4), min=round((time.time() - t0) / 60, 1))
        if len(va): rec["val_auc"] = round(macro_auc(Yva, predict(va), Wva), 4)
        if len(gold): rec["gold_auc"] = round(macro_auc(gold.values, predict(list(gold.index))), 4)
        hist.append(rec); log("EPOCH", json.dumps(rec))
        json.dump({"args": vars(args), "hist": hist}, open(os.path.join(args.out, "results.json"), "w"), indent=1)
        done_batches = 0; save_ckpt(ep + 1, 0)
        if stop["sig"]: log(f"{stop['sig']}: checkpointed after epoch {ep+1}, exiting for requeue"); sys.exit(INTERRUPTED)

    torch.save(net.bb.state_dict(), os.path.join(args.out, "backbone.pt")); torch.save(net.head.state_dict(), os.path.join(args.out, "head.pt"))
    torch.save(net.state_dict(), os.path.join(args.out, "full.pt"))
    json.dump(dict(depth=args.depth, res=shape[-1], cache_depth=shape[1], cache_side=shape[-1], slots=SLOTS, arch=args.arch, triplet=True, head=args.head,
                   span_lo=args.span_lo, span_hi=args.span_hi), open(os.path.join(args.out, "geometry.json"), "w"))
    log("predicting all studies for export ..."); P = predict(studies)
    np.savez(os.path.join(args.out, "preds.npz"), studies=np.array(studies), P=P.astype(np.float32))
    if os.path.exists(ckpt_path): os.remove(ckpt_path)     # finished: preds.npz marks completion, the optimizer state is dead weight
    log("DONE", json.dumps(hist[-1]))


if __name__ == "__main__":
    main()
