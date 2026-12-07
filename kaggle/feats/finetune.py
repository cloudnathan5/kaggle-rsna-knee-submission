"""Fine-tune an ImageNet ResNet18 end-to-end on the uint8 cache (2.5D: shared backbone over 5 slots x 16 slices,
mean+max pooling per slot, linear head). Masked BCE on weak labels; fold-0 validation + gold-58 each epoch.
Saves the best backbone (torchvision resnet18 state_dict, fc stripped) as resnet18ft_imagenet.pt for extract_feats.py / infer_feat.py,
plus the full model (backbone + head) as finetune_full.pt and results.json.
Bundled after train_wnn.py (uses LABELS, macro_auc, per_label_auc, log).
"""
import argparse, glob, os, json, time
import numpy as np, pandas as pd

SLOTS = [0, 2, 4, 1, 3]; DEPTH = 16; RES = 224   # overridden by --depth/--res


def main_ft(argv=None):
    import torch, torch.nn as nn, torchvision
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--weak", required=True); ap.add_argument("--gold", required=True); ap.add_argument("--out", default=".")
    ap.add_argument("--weights", default="", help="ImageNet state_dict (.pt) for --arch; empty = torchvision download")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "effb0"])
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--accum", type=int, default=2); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--final", action="store_true", help="train on all labelled studies (no validation)")
    ap.add_argument("--holdgold", action="store_true", help="train on every weak-labelled study but hold out the 58 gold ones, so gold_auc stays a clean held-out metric (+26%% data vs a fold, unlike --final which trains on gold and makes gold_auc meaningless)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--mask_band", type=float, default=0.1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--depth", type=int, default=16, help="slices sampled per series"); ap.add_argument("--res", type=int, default=224, help="backbone input size")
    ap.add_argument("--triplet", action="store_true", help="each sampled slice -> 3-channel image of (z-1, z, z+1)")
    ap.add_argument("--lut_head", action="store_true", help="replace the linear classifier with a differentiable weightless (LUT) head trained jointly")
    ap.add_argument("--lut_neurons", type=int, default=20000); ap.add_argument("--lut_bits", type=int, default=4)
    ap.add_argument("--lut_T", type=int, default=8); ap.add_argument("--ste_slope", type=float, default=4.0)
    ap.add_argument("--aux_linear", type=float, default=0.5, help="weight of an auxiliary linear head used ONLY during training, so the backbone still gets a strong gradient (inference uses the LUT head alone)")
    ap.add_argument("--span_lo", type=float, default=0.0); ap.add_argument("--span_hi", type=float, default=1.0)
    ap.add_argument("--alt_p", type=float, default=0.0, help="probability of drawing a training sample from the `alt` cache (second-choice series per slot) instead of the primary; 0 = ignore it entirely. Eval always uses the primary.")
    ap.add_argument("--teacher", default="", help="npz (studies, P) of out-of-fold teacher probabilities, from scripts/assemble_oof.py (same rule as scripts/train_local.py)")
    ap.add_argument("--alpha", type=float, default=0.5, help="training target = (1-alpha)*weak + alpha*teacher where the weak label is confident; teacher alone where it is masked")
    args = ap.parse_args(argv); os.makedirs(args.out, exist_ok=True)
    global DEPTH, RES; DEPTH, RES = args.depth, args.res
    torch.manual_seed(args.seed); dev = "cuda" if torch.cuda.is_available() else "cpu"; log("device", dev)

    vols, studies = load_cache(args.cache, exclude="alt")
    avols, astudies = (load_cache(args.cache, only="alt") if args.alt_p > 0 else ([], []))
    if args.limit: studies = studies[:args.limit]
    weak = pd.read_csv(args.weak).set_index("StudyInstanceUID")[LABELS]; gold = pd.read_csv(args.gold).set_index("StudyInstanceUID")[LABELS]
    sidx = {s: i for i, s in enumerate(studies)}; weak = weak[weak.index.isin(sidx)]; gold = gold[gold.index.isin(sidx)]
    gold_rows = np.array([sidx[s] for s in gold.index], dtype=np.int64); train_pool = weak.index[~weak.index.isin(gold.index)]
    Y = weak.loc[train_pool].values.astype(np.float32); W = (np.abs(Y - 0.5) >= args.mask_band).astype(np.float32); rows = np.array([sidx[s] for s in train_pool])
    rng = np.random.default_rng(args.seed); fold_of = rng.integers(0, args.folds, len(rows))
    Yt, Wt = Y, W                                      # training targets; Y/W stay the raw weak labels for evaluation
    if args.teacher:
        z = np.load(args.teacher); T = pd.DataFrame(z["P"], index=z["studies"], columns=LABELS).loc[train_pool].values.astype(np.float32)
        Yt = np.where(W > 0, (1 - args.alpha) * Y + args.alpha * T, T).astype(np.float32); Wt = np.ones_like(W)
        log(f"distillation: teacher {args.teacher}, alpha {args.alpha}; supervised cells {W.mean():.3f} -> 1.000")
    if args.final:
        tr = np.concatenate([rows, gold_rows]); Ytr = np.concatenate([Yt, gold.values.astype(np.float32)]); Wtr = np.concatenate([Wt, np.ones((len(gold_rows), 12), np.float32)]); va = np.array([], np.int64); Yva = Wva = None
    elif args.holdgold:
        tr = rows; Ytr, Wtr = Yt, Wt; va = np.array([], np.int64); Yva = Wva = None      # gold_rows excluded from train_pool above -> gold_auc is clean
    else:
        m = fold_of != args.fold; tr, va = rows[m], rows[~m]; Ytr, Wtr, Yva, Wva = Yt[m], Wt[m], Y[~m], W[~m]
    log(f"train {len(tr)}  val {len(va)}  gold {len(gold_rows)}")

    # ---------------- data
    offsets = np.cumsum([0] + [v.shape[0] for v in vols])
    def get_vol(i):
        k = int(np.searchsorted(offsets, i, side="right") - 1); return np.asarray(vols[k][i - offsets[k]])[SLOTS]     # 5,32,192,192
    aoffsets = np.cumsum([0] + [v.shape[0] for v in avols]) if avols else None
    alt_of = {sidx[s]: i for i, s in enumerate(astudies) if s in sidx}                                                 # primary row -> alt row
    def get_vol_alt(i):
        k = int(np.searchsorted(aoffsets, i, side="right") - 1); return np.asarray(avols[k][i - aoffsets[k]])[SLOTS]
    if avols: log(f"alt cache: {len(astudies)} studies, alt_p={args.alt_p}, overlap {len(alt_of)}")
    DC = vols[0].shape[2]; zs_base = np.linspace(args.span_lo * (DC - 1), args.span_hi * (DC - 1), DEPTH)
    log(f"cache depth {DC}, side {vols[0].shape[3]}; sampling {DEPTH} slices in span [{args.span_lo},{args.span_hi}], triplet={args.triplet}, backbone res {RES}")
    def pick(v, zs):
        """v [slots, DC, S, S] -> [slots, DEPTH, S, S] or, with --triplet, [slots, DEPTH, 3, S, S] (neighbours clipped at the ends)."""
        if not args.triplet: return v[:, zs]
        return v[:, np.clip(np.stack([zs - 1, zs, zs + 1], 1), 0, DC - 1)]
    class DS(torch.utils.data.Dataset):
        def __init__(self, idx, y=None, w=None, train=False): self.idx, self.y, self.w, self.train = idx, y, w, train
        def __len__(self): return len(self.idx)
        def __getitem__(self, j):
            i = int(self.idx[j])
            v = get_vol_alt(alt_of[i]) if (self.train and alt_of and i in alt_of and np.random.rand() < args.alt_p) else get_vol(i)
            if self.train:
                zs = np.clip(np.round(zs_base + np.random.uniform(-1, 1)), 0, DC - 1).astype(int)
                v = pick(v, zs)
                if np.random.rand() < 0.5: v = v[..., ::-1]
                dy, dx = np.random.randint(-8, 9, 2); v = np.roll(v, (dy, dx), axis=(-2, -1))
            else:
                v = pick(v, np.round(zs_base).astype(int))
            x = torch.from_numpy(np.ascontiguousarray(v))                                 # 5,DEPTH,S,S uint8
            if self.y is None: return x, torch.zeros(12), torch.zeros(12)
            return x, torch.from_numpy(self.y[j]), torch.from_numpy(self.w[j])
    dl_tr = torch.utils.data.DataLoader(DS(tr, Ytr, Wtr, True), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    def loader(idx): return torch.utils.data.DataLoader(DS(idx), batch_size=args.batch, shuffle=False, num_workers=args.workers)

    # ---------------- model
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            if args.arch == "resnet18": bb = torchvision.models.resnet18(weights=None if args.weights else torchvision.models.ResNet18_Weights.IMAGENET1K_V1); C = 512
            elif args.arch == "resnet34": bb = torchvision.models.resnet34(weights=None if args.weights else torchvision.models.ResNet34_Weights.IMAGENET1K_V1); C = 512
            else: bb = torchvision.models.efficientnet_b0(weights=None if args.weights else torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1); C = 1280
            if args.weights: bb.load_state_dict(torch.load(args.weights, map_location="cpu"))
            if hasattr(bb, "fc"): bb.fc = nn.Identity()
            else: bb.classifier = nn.Identity()
            self.bb = bb
            F_ = len(SLOTS) * 2 * C
            self.lut = args.lut_head
            if args.lut_head:
                # weightless classifier: BatchNorm -> fixed thermometer thresholds (STE bits) -> LUT layer -> mean over neurons
                rng = np.random.default_rng(args.seed)
                self.bn = nn.BatchNorm1d(F_)
                self.register_buffer("thr", torch.tensor(np.quantile(np.random.default_rng(0).standard_normal(100000), np.linspace(0, 1, args.lut_T + 2)[1:-1]), dtype=torch.float32))
                self.register_buffer("lut_idx", torch.from_numpy((rng.integers(0, F_, (args.lut_neurons, args.lut_bits)) * args.lut_T + rng.integers(0, args.lut_T, (args.lut_neurons, args.lut_bits))).astype(np.int64)))
                self.register_buffer("lut_w", torch.tensor([1 << (args.lut_bits - 1 - j) for j in range(args.lut_bits)], dtype=torch.float32))
                self.table = nn.Parameter(torch.randn(args.lut_neurons, 1 << args.lut_bits, 12) * 0.05)
                self.bias = nn.Parameter(torch.zeros(12))
                self.aux = nn.Sequential(nn.Dropout(0.3), nn.Linear(F_, 12)) if args.aux_linear > 0 else None
                self.LUT = LUTFunction.build()
                _orig = self.LUT.forward
                def _fwd(ctx, bits, table, idx, weights):
                    ctx.H = bits.shape[1]; return _orig(ctx, bits, table, idx, weights)
                self.LUT.forward = staticmethod(_fwd)
            else:
                self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(F_, 12))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        def forward(self, x):                                                              # B,5,16,192,192 uint8
            B = x.shape[0]
            x = x.reshape(-1, 3 if args.triplet else 1, x.shape[-2], x.shape[-1]).float().div_(255)
            if x.shape[-1] != RES: x = nn.functional.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False)
            x = ((x if args.triplet else x.expand(-1, 3, -1, -1)) - self.mean) / self.std
            f = self.bb(x).reshape(B, len(SLOTS), DEPTH, -1)                                 # B,5,DEPTH,C
            f = torch.cat([f.mean(2), f.max(2)[0]], -1).reshape(B, -1)
            if not self.lut: return self.head(f)
            z = self.bn(f.float())
            pre = z[:, :, None] - self.thr[None, None, :]                       # B, F, T
            soft = torch.sigmoid(args.ste_slope * pre); hard = (pre > 0).float()
            bits = (hard + soft - soft.detach()).reshape(B, -1)                  # straight-through bits
            out = self.LUT.apply(bits, self.table, self.lut_idx, self.lut_w).mean(1) + self.bias
            return (out, self.aux(f)) if (self.training and self.aux is not None) else out
    net = Net().to(dev)
    head_params = [p for n_, p in net.named_parameters() if not n_.startswith("bb.")]
    opt = torch.optim.AdamW([{"params": net.bb.parameters(), "lr": args.lr}, {"params": head_params, "lr": args.head_lr}], weight_decay=1e-4)
    steps = args.epochs * (len(dl_tr) // args.accum); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=max(1, steps), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda")); bce = nn.BCEWithLogitsLoss(reduction="none")

    def predict(idx):
        net.eval(); out = []
        with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
            for x, _, _ in loader(idx): out.append(net(x.to(dev)).float().cpu().numpy())
        net.train(); return np.concatenate(out) if out else np.zeros((0, 12), np.float32)

    best, hist = -1.0, []
    for ep in range(args.epochs):
        t0 = time.time(); tot = 0.0; nb = 0; opt.zero_grad()
        for it, (x, y, w) in enumerate(dl_tr):
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                logits = net(x.to(dev)); yb, wb = y.to(dev), w.to(dev)
                def masked(o): return (bce(o.float(), yb) * wb).sum() / wb.sum().clamp(min=1)
                loss = (masked(logits[0]) + args.aux_linear * masked(logits[1])) if isinstance(logits, tuple) else masked(logits)
                loss = loss / args.accum
            scaler.scale(loss).backward(); tot += loss.item() * args.accum; nb += 1
            if (it + 1) % args.accum == 0:
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 2.0); scaler.step(opt); scaler.update(); opt.zero_grad()
                if sched.last_epoch < steps - 1: sched.step()
            if it % 200 == 0: log(f"ep {ep+1} it {it}/{len(dl_tr)} loss {tot/max(nb,1):.4f}")
        rec = dict(epoch=ep + 1, loss=tot / max(nb, 1), min=round((time.time() - t0) / 60, 1))
        if len(va): rec["val_auc"] = macro_auc(Yva, predict(va), Wva)
        if len(gold_rows) > 5: Pg = predict(gold_rows); rec["gold_auc"] = macro_auc(gold.values, Pg); rec["gold_per_label"] = per_label_auc(gold.values, Pg)
        hist.append(rec); log("FT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "gold_per_label"}))
        score = rec.get("val_auc", rec.get("gold_auc", ep))
        if args.final or score > best:
            best = score
            torch.save(net.bb.state_dict(), os.path.join(args.out, f"{args.arch}ft_imagenet.pt")); torch.save(net.state_dict(), os.path.join(args.out, "finetune_full.pt"))
            json.dump(dict(depth=DEPTH, res=RES, cache_depth=int(DC), cache_side=int(vols[0].shape[3]), slots=SLOTS, arch=args.arch, triplet=bool(args.triplet), span_lo=args.span_lo, span_hi=args.span_hi, lut_head=bool(args.lut_head)), open(os.path.join(args.out, "geometry.json"), "w"))
            log(f"saved checkpoint (score {best:.4f})")
        json.dump({"args": vars(args), "hist": hist, "best": best}, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    log("DONE best", best)
