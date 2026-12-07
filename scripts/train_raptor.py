"""The public clean CoAtNet recipe (nartaa / dreaddevelopment train_knee.py, .work/nartaa_assets/) on our zstd caches.
Differences from train_local.py, all taken from that script:
  - a study is a BAG of 3-slice windows drawn from ALL slots: TRAINING samples k random windows (default 12) per study per epoch,
    EVAL uses k_eval windows spread evenly over the valid centres (their final models score 94 windows)
  - central --crop (0.8) of the cached window, resized on the GPU to --res, ImageNet norm (their current inference; --norm none =
    the old [0,1] default); no flips/rolls, only +-10% brightness jitter
  - per-finding attention MIL head (train_local.AttnHead), BCE with pos_weight = clip((1-prev)/prev, 1, 10) on SOFT labels, unmasked
  - OneCycle (pct .15), grad clip 3.0, AdamW (bb lr 4e-5, head 2e-3, wd .06 = their 0.940 run), effective batch 16
  - the exported model is the average of the LAST 3 epochs' weights (they average the top-3 by gold; selecting on gold-58 would
    leave no clean metric, and their picks were epochs 11-15 of 16 anyway)
Window centres: slot s, slice c with 1 <= c <= DC-2 (triplet c-1,c,c+1 stays inside the slot); slots that are all zero (missing
series) are skipped. Eval order = slot order [0,2,4,1,3], centres ascending, evenly spaced picks over that list.

usage (cluster/job.sbatch mode raptor):
  scripts/train_raptor.py --cache .work/cache3z --out .work/runs/rc1 --holdgold [--teacher oof.npz --alpha .5]
Outputs: full.pt (backbone+head, averaged), backbone.pt, head.pt, geometry.json (mode raptor), results.json, preds.npz (--export)."""
import argparse, json, os, signal, sys, time
import numpy as np, pandas as pd, zstandard as zstd
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_local import LABELS, SLOTS as SLOTS5, ARCHS, make_backbone, AttnHead, macro_auc, EpochSampler, INTERRUPTED, _worker_init, log


def slot_order(shape):
    """5-slot caches (v2/v3) are read in train_local's slot order [0,2,4,1,3]; the v5 cache is ONE 96-slice slot [1, 96, S, S]."""
    return list(SLOTS5) if shape[0] == 5 else list(range(shape[0]))


def cache_tag(shape):
    return "v5" if shape[0] == 1 and shape[1] == 96 else ""


def centres(v, DC):
    """[(slot_pos, c)] valid window centres of one study volume v [5, DC, S, S] (already in SLOTS order)."""
    return [(s, c) for s in range(v.shape[0]) if v[s].any() for c in range(1, DC - 1)]


def pick_eval(cs, k):
    if len(cs) <= k: return cs
    return [cs[i] for i in np.round(np.linspace(0, len(cs) - 1, k)).astype(int)]


class Bag(torch.utils.data.Dataset):
    def __init__(self, root, uids, shape, k, train, y=None, alt_root="", alt_set=frozenset(), alt_p=0.0):
        self.root, self.uids, self.shape, self.k, self.train, self.y = root, uids, shape, k, train, y
        self.alt_root, self.alt_set, self.alt_p = alt_root, alt_set, alt_p

    def __len__(self): return len(self.uids)

    def __getitem__(self, j):
        u = self.uids[j]
        root = self.alt_root if (self.train and u in self.alt_set and np.random.rand() < self.alt_p) else self.root
        v = np.frombuffer(zstd.ZstdDecompressor().decompress(open(os.path.join(root, u + ".zst"), "rb").read()), np.uint8).reshape(self.shape)[slot_order(self.shape)]
        cs = centres(v, self.shape[1]) or [(0, 1)]
        if self.train: sel = [cs[i] for i in np.random.choice(len(cs), self.k, replace=len(cs) < self.k)]
        else: sel = pick_eval(cs, self.k); sel = sel + [sel[-1]] * (self.k - len(sel))     # pad (rare: very short studies)
        x = np.stack([v[s, c - 1:c + 2] for s, c in sel])                                  # k, 3, S, S uint8
        x = torch.from_numpy(np.ascontiguousarray(x))
        y = torch.zeros(12) if self.y is None else torch.from_numpy(self.y[j])
        return x, y


def prep(x, res, crop, norm, gain=None):
    """uint8 windows [N, 3, S, S] -> network input [N, 3, res, res]: central `crop` fraction (their efficient model: 0.8 of the
    stored crop), bilinear resize to res, optional per-window gain (training jitter), then ImageNet normalisation (norm='imagenet',
    as their current inference) or plain [0,1] (norm='none', the older train_knee.py default). Shared with extract_raptor.py and
    mirrored in infer_multi.py's raptor path."""
    x = x.float().div_(255) if x.dtype == torch.uint8 else x.div(255)
    S = x.shape[-1]; c = int(round(S * crop))
    if c < S: o = (S - c) // 2; x = x[..., o:o + c, o:o + c]
    if x.shape[-1] != res: x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    if gain is not None: x = (x * gain).clamp_(0, 1)
    if norm == "imagenet":
        x = (x - x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return x


class RaptorNet(nn.Module):
    def __init__(self, arch, res, crop=0.8, norm="imagenet", pretrained=True):
        super().__init__()
        self.bb = make_backbone(arch, pretrained, res); self.res, self.crop, self.norm = res, crop, norm
        with torch.no_grad(): C = self.bb.eval()(torch.zeros(1, 3, res, res)).shape[-1]
        self.bb.train(); self.head = AttnHead(C)

    def windows(self, x, jitter=False):                 # x: B, K, 3, S, S uint8 -> B, K, C
        B, K = x.shape[:2]
        gain = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.9, 1.1).repeat_interleave(K, 0) if jitter else None   # one +-10% gain per STUDY, as train_knee.py
        return self.bb(prep(x.reshape(B * K, *x.shape[2:]), self.res, self.crop, self.norm, gain)).float().reshape(B, K, -1)

    def forward(self, x, jitter=False):
        return self.head(self.windows(x, jitter))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=".work/cache3z"); ap.add_argument("--out", default=".work/runs/rtmp")
    ap.add_argument("--weak", default="data/labels/weak_labels_hybrid.csv", help="csv or parquet: StudyInstanceUID + 12 soft labels")
    ap.add_argument("--gold", default="data/labels/gold_58.csv")
    ap.add_argument("--arch", default="coatnet2", choices=list(ARCHS)); ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--crop", type=float, default=0.8, help="central fraction of the cached crop fed to the net (v3 150 mm -> 120 mm)")
    ap.add_argument("--norm", default="imagenet", choices=["imagenet", "none"])
    ap.add_argument("--k", type=int, default=12); ap.add_argument("--k_eval", type=int, default=94)
    ap.add_argument("--epochs", type=int, default=16); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--bb_lr", type=float, default=4.01e-5); ap.add_argument("--head_lr", type=float, default=1.95e-3); ap.add_argument("--wd", type=float, default=0.0588)
    ap.add_argument("--avg_last", type=int, default=3); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdgold", action="store_true"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--teacher", default=""); ap.add_argument("--alpha", type=float, default=0.5, help="target = (1-alpha)*label + alpha*teacher")
    ap.add_argument("--alt_cache", default=""); ap.add_argument("--alt_p", type=float, default=0.0)
    ap.add_argument("--grad_ckpt", action="store_true"); ap.add_argument("--export", action="store_true", help="predict every cache study at the end (preds.npz)")
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "full.pt")): log(f"{a.out} already finished"); return
    stop = {"sig": None}
    def on_signal(sig, _): stop["sig"] = signal.Signals(sig).name
    signal.signal(signal.SIGTERM, on_signal); signal.signal(signal.SIGUSR1, on_signal)
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"
    torch.backends.cudnn.benchmark = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    idx = pd.read_csv(os.path.join(a.cache, "index.csv")); studies = idx.StudyInstanceUID.tolist(); sset = set(studies)
    shape = tuple(int(s) for s in idx["shape"].iloc[0].split("x"))
    weak = (pd.read_parquet(a.weak) if a.weak.endswith(".parquet") else pd.read_csv(a.weak)).set_index("StudyInstanceUID")[LABELS]
    gold = pd.read_csv(a.gold).set_index("StudyInstanceUID")[LABELS]; gold = gold[gold.index.isin(sset)]
    pool = [u for u in weak.index if u in sset and u not in gold.index]
    Y = weak.loc[pool].values.astype(np.float32)
    if a.teacher:
        z = np.load(a.teacher); T = pd.DataFrame(z["P"], index=z["studies"], columns=LABELS).loc[pool].values.astype(np.float32)
        Y = ((1 - a.alpha) * Y + a.alpha * T).astype(np.float32); log(f"distillation: teacher {a.teacher}, alpha {a.alpha}")
    if a.final: tr = pool + list(gold.index); Ytr = np.concatenate([Y, gold.values.astype(np.float32)])
    else: tr, Ytr = pool, Y                              # --holdgold (default): gold-58 stays a clean held-out metric
    prev = np.clip(Ytr.mean(0), 0.03, 0.7); pw = torch.tensor(np.clip((1 - prev) / prev, 1, 10), dtype=torch.float32, device=dev)
    log(f"{a.arch}@{a.res}: train {len(tr)} gold {len(gold)} cache {shape} k {a.k}/{a.k_eval} batch {a.bs}x{a.accum} pos_weight {np.round(pw.cpu().numpy(), 2).tolist()}")

    alt_set = frozenset()
    if a.alt_p > 0: alt_set = frozenset(pd.read_csv(os.path.join(a.alt_cache, "index.csv")).StudyInstanceUID); log(f"alt cache {a.alt_cache} alt_p {a.alt_p}")
    sampler = EpochSampler(len(tr), a.seed)
    dl = torch.utils.data.DataLoader(Bag(a.cache, tr, shape, a.k, True, Ytr, a.alt_cache, alt_set, a.alt_p), batch_size=a.bs, sampler=sampler,
                                     num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=True, prefetch_factor=4, worker_init_fn=_worker_init)
    def loader(u): return torch.utils.data.DataLoader(Bag(a.cache, u, shape, a.k_eval, False), batch_size=2, num_workers=a.workers, pin_memory=True)

    net = RaptorNet(a.arch, a.res, a.crop, a.norm).to(dev)
    if a.grad_ckpt: net.bb.set_grad_checkpointing(True)
    opt = torch.optim.AdamW([{"params": net.bb.parameters(), "lr": a.bb_lr}, {"params": net.head.parameters(), "lr": a.head_lr}], weight_decay=a.wd)
    steps = max(1, a.epochs * (len(dl) // a.accum))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.bb_lr, a.head_lr], total_steps=steps, pct_start=0.15)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)

    def step_loss(x, y):
        x = x.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return bce(net(x, jitter=True).float(), y.to(dev))

    def predict(u):
        net.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, _ in loader(u): out.append(torch.sigmoid(net(x.to(dev, non_blocking=True)).float()).cpu().numpy())
        net.train(); return np.concatenate(out)

    if a.bench:
        it = iter(dl)
        for s in range(a.bench + 3):
            if s == 3: torch.cuda.synchronize(); t0 = time.time()
            x, y = next(it); step_loss(x, y).backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); sps = a.bench * a.bs / (time.time() - t0)
        log(f"BENCH {a.arch}@{a.res} k={a.k}: {sps:.1f} studies/s -> {len(tr)/sps/60:.1f} min/epoch, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB"); return

    hist, start_ep, keep = [], 0, []
    def save_ckpt(ep):
        torch.save(dict(epoch=ep, hist=hist, keep=keep, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        rng=(torch.get_rng_state(), np.random.get_state())), ckpt_path + ".tmp"); os.replace(ckpt_path + ".tmp", ckpt_path)
    if os.path.exists(ckpt_path):
        c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        torch.set_rng_state(c["rng"][0]); np.random.set_state(c["rng"][1]); hist, start_ep, keep = c["hist"], c["epoch"], c["keep"]
        log(f"RESUMED at epoch {start_ep + 1} (a pause loses the partial epoch)")
    for ep in range(start_ep, a.epochs):
        sampler.epoch = ep; t0 = time.time(); tot = nb = 0; opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl):
            loss = step_loss(x, y); (loss / a.accum).backward(); tot += loss.item(); nb += 1
            if (i + 1) % a.accum == 0:
                nn.utils.clip_grad_norm_(net.parameters(), 3.0); opt.step(); opt.zero_grad(set_to_none=True)
                if sched.last_epoch < steps - 1: sched.step()
            if stop["sig"]: log(f"{stop['sig']}: exiting mid-epoch {ep+1}, resumes from the last epoch checkpoint"); sys.exit(INTERRUPTED)
            if i % 100 == 0: log(f"ep {ep+1} it {i}/{len(dl)} loss {tot/nb:.4f}")
        rec = dict(epoch=ep + 1, loss=round(tot / nb, 4), min=round((time.time() - t0) / 60, 1))
        if len(gold) and not a.final: rec["gold_auc"] = round(macro_auc(gold.values, predict(list(gold.index))), 4)
        hist.append(rec); log("EPOCH", json.dumps(rec))
        if ep >= a.epochs - a.avg_last: keep.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()}); keep = keep[-a.avg_last:]
        json.dump({"args": vars(a), "hist": hist}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
        save_ckpt(ep + 1)
        if stop["sig"]: log(f"{stop['sig']}: checkpointed after epoch {ep+1}"); sys.exit(INTERRUPTED)

    if len(keep) > 1:
        avg = {k: (sum(s[k].double() for s in keep) / len(keep)).to(keep[0][k].dtype) if keep[0][k].is_floating_point() else keep[-1][k] for k in keep[0]}
        net.load_state_dict(avg)
    res = {"hist": hist}
    if len(gold) and not a.final:
        res["gold_avg"] = round(macro_auc(gold.values, predict(list(gold.index))), 4); log(f"averaged last {len(keep)} epochs: gold {res['gold_avg']}")
    torch.save(net.bb.state_dict(), os.path.join(a.out, "backbone.pt")); torch.save(net.head.state_dict(), os.path.join(a.out, "head.pt"))
    torch.save(net.state_dict(), os.path.join(a.out, "full.pt"))
    json.dump(dict(mode="raptor", arch=a.arch, res=a.res, k_eval=a.k_eval, norm=a.norm, crop=a.crop, head="attn", slots=slot_order(shape), cache=cache_tag(shape),
                   cache_depth=shape[1], cache_side=shape[-1]), open(os.path.join(a.out, "geometry.json"), "w"))
    json.dump({"args": vars(a), **res}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    if a.export:
        log("predicting all studies ..."); P = predict(studies); np.savez(os.path.join(a.out, "preds.npz"), studies=np.array(studies), P=P.astype(np.float32))
    if os.path.exists(ckpt_path): os.remove(ckpt_path)
    log("DONE", json.dumps(res.get("gold_avg")))


if __name__ == "__main__":
    main()
