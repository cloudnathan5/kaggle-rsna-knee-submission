"""Weightless (n-tuple / LUT) network for RSNA knee study-level classification.

Pipeline
  cache  [n,6,32,192,192] uint8  -> per-slot downsample (every 2nd slice, 3x3 avg pool) -> 16x64x64
         -> thermometer encode with T fixed thresholds -> flat bit vector per study (packed)
  mapping: N neurons, each reads n bits from a local 3D window of one slot (fixed random, seeded)
  address: per (study, neuron) integer in [0, 2^n)  (precomputed once, uint8/uint16)
  models:
    nb   -> closed-form per-neuron, per-address log-odds (WiSARD-style naive Bayes, Laplace-smoothed)
    sgd  -> learnable table entries, logits_c = mean_neurons T_c[neuron, address]  (EmbeddingBag mean, sparse Adam)
Evaluation: K-fold over weak-labelled studies (cells at exactly 0.5 = report silent are masked),
            plus macro AUC on the 58 gold studies (never trained on).
Runs locally (uv run python train_wnn.py --cache <dir> ...) and on Kaggle (see run_kaggle.py).
"""
import argparse, glob, os, time, json, sys
import numpy as np, pandas as pd

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
def load_cache(cache_dir, only=None, exclude=None):
    """only/exclude filter shard paths by substring, so a primary and an `alt` cache mounted side by side
    under /kaggle/input are not silently concatenated into one study list."""
    vols, studies = [], []
    for f in sorted(glob.glob(os.path.join(cache_dir, "**", "volumes_*.npy"), recursive=True)):
        if only is not None and only not in f: continue
        if exclude is not None and exclude in f: continue
        k = os.path.basename(f).split("_")[1].split(".")[0]
        s = pd.read_csv(os.path.join(os.path.dirname(f), f"studies_{k}.csv"))["StudyInstanceUID"].tolist()
        v = np.load(f, mmap_mode="r")
        assert len(s) == v.shape[0], (f, len(s), v.shape)
        vols.append(v); studies += s
    log(f"cache: {len(vols)} shard(s), {len(studies)} studies, shape {vols[0].shape[1:]}")
    return vols, studies


POOL = 3   # set from --pool: 192 -> 192/POOL, then center-crop to `size`

def downsample(v, depth, size):
    """v [6,32,192,192] uint8 (already slot-selected: [k,32,192,192]) -> [k,depth,size,size] float via POOL then center crop."""
    D, S = v.shape[1], v.shape[2]
    zs = np.linspace(0, D - 1, depth).round().astype(int)
    v = v[:, zs].astype(np.float32)
    if POOL > 1:
        m = (S // POOL) * POOL
        v = v[:, :, :m, :m].reshape(v.shape[0], depth, m // POOL, POOL, m // POOL, POOL).mean(axis=(3, 5))
    S2 = v.shape[-1]; o = (S2 - size) // 2
    assert o >= 0, f"crop {size} larger than pooled frame {S2} (pool={POOL}); reduce --size/--pad or --pool"
    return v[:, :, o:o + size, o:o + size]


DIFFBITS = 0   # set from --diffbits: number of extra sign-of-difference planes per pixel (0, 4 or 6)

def diff_planes(v, n):
    """v [k,depth,S,S] float -> [k,depth,S,S,n] bool: v(p) > v(p + offset) for n neighbour offsets (edge/texture bits)."""
    k, D, S, _ = v.shape
    outs = []
    offs = [(0, 0, 1), (0, 1, 0), (0, 0, 2), (0, 2, 0), (1, 0, 0), (0, 1, 1)][:n]
    for dz, dy, dx in offs:
        sh = np.zeros_like(v)
        sh[:, :D - dz, :S - dy, :S - dx] = v[:, dz:, dy:, dx:]
        outs.append(v > sh + 2.0)   # small margin to suppress noise
    return np.stack(outs, -1)


SCALES = None  # list of pool factors; None -> [POOL]. Each scale is encoded at the same crop size and appended as extra pseudo-slots.

def encode_study(vol6, slots, depth, size, thresholds):
    """vol6 [6,32,192,192] uint8 -> packed bits (uint8) for the chosen slots (x scales). Bit layout per pixel: T thermometer bits then DIFFBITS."""
    global POOL
    outs = []
    for pf in (SCALES or [POOL]):
        POOL = pf
        v = downsample(vol6[slots], depth, size)                      # k,depth,size,size
        bits = v[..., None] >= thresholds                             # k,depth,size,size,T
        if DIFFBITS: bits = np.concatenate([bits, diff_planes(v, DIFFBITS)], -1)
        outs.append(bits.reshape(-1))
    return np.packbits(np.concatenate(outs))


def encode_all(vols, slots, depth, size, thresholds, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    n_bits = len(SCALES or [POOL]) * len(slots) * depth * size * size * (len(thresholds) + DIFFBITS)
    tasks = [(vi, i) for vi, v in enumerate(vols) for i in range(v.shape[0])]
    packed = np.zeros((len(tasks), (n_bits + 7) // 8), np.uint8)
    t0 = time.time()

    def work(j):
        vi, i = tasks[j]
        packed[j] = encode_study(np.asarray(vols[vi][i]), slots, depth, size, thresholds)
    with ThreadPoolExecutor(workers) as ex:
        for j, _ in enumerate(ex.map(work, range(len(tasks))), 1):
            if j % 500 == 0 or j == len(tasks):
                log(f"encoded {j}/{len(tasks)}  {time.time()-t0:.0f}s")
    return packed, n_bits


def pool_all(vols, slots, depth, size, workers=4):
    """uint8 [M, len(slots), depth, size, size] pooled volumes (for the CNN reference)."""
    from concurrent.futures import ThreadPoolExecutor
    tasks = [(vi, i) for vi, v in enumerate(vols) for i in range(v.shape[0])]
    out = np.zeros((len(tasks), len(slots), depth, size, size), np.uint8)
    def work(j):
        vi, i = tasks[j]
        out[j] = downsample(np.asarray(vols[vi][i])[slots], depth, size).astype(np.uint8)
    with ThreadPoolExecutor(workers) as ex: list(ex.map(work, range(len(tasks))))
    return out


def fit_cnn(X, Y, W, X_val=None, Y_val=None, W_val=None, epochs=15, lr=1e-3, batch=16, seed=0, gold=None, width=24):
    """Small 3D CNN reference. X uint8 [M, C, D, H, W]."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = X.shape[1]
    def block(i, o): return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(), nn.MaxPool3d((1, 2, 2)))
    net = nn.Sequential(block(C, width), block(width, width * 2), nn.MaxPool3d((2, 1, 1)), block(width * 2, width * 4), block(width * 4, width * 4),
                        nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(width * 4, 12)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(X) + batch - 1) // batch))
    bce = nn.BCEWithLogitsLoss(reduction="none"); Yt, Wt = torch.tensor(Y), torch.tensor(W)
    def tens(a): return torch.from_numpy(a).float().div_(255).to(dev)
    def predict(A):
        net.eval(); out = []
        with torch.no_grad():
            for a in range(0, len(A), 32): out.append(net(tens(A[a:a + 32])).cpu().numpy())
        net.train(); return np.concatenate(out)
    hist = []
    for ep in range(epochs):
        perm = np.random.default_rng(seed + ep).permutation(len(X)); tot = 0.0
        for a in range(0, len(X), batch):
            b = perm[a:a + batch]; xb = tens(X[b])
            if np.random.rand() < 0.5: xb = xb.flip(-1)   # horizontal flip augmentation
            loss = (bce(net(xb), Yt[b].to(dev)) * Wt[b].to(dev)).sum() / Wt[b].sum().clamp(min=1).to(dev)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        rec = dict(epoch=ep + 1, loss=tot / len(X))
        if X_val is not None: rec["val_auc"] = macro_auc(Y_val, predict(X_val), W_val)
        if gold is not None: rec["gold_auc"] = macro_auc(gold[1], predict(gold[0]), None)
        hist.append(rec); log("CNN", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}))
    return predict, hist


def make_mapping(n_neurons, n_bits_per, slots, depth, size, T, window, seed):
    """Structured mapping: per neuron n (slot, z, y, x, t) tuples inside a local window of one slot. Returns int64 [N, n, 5]."""
    rng = np.random.default_rng(seed)
    dz, dy, dx = window
    m = np.zeros((n_neurons, n_bits_per, 5), np.int64)
    for j in range(n_neurons):
        s = rng.integers(len(slots))
        z0 = rng.integers(0, max(1, depth - dz + 1)); y0 = rng.integers(0, size - dy + 1); x0 = rng.integers(0, size - dx + 1)
        nz = min(depth, z0 + dz) - z0
        cand = rng.choice(nz * dy * dx * T, n_bits_per, replace=False)
        t = cand % T; c = cand // T; xx = c % dx; c //= dx; yy = c % dy; zz = c // dy
        m[j, :, 0] = s; m[j, :, 1] = z0 + zz; m[j, :, 2] = y0 + yy; m[j, :, 3] = x0 + xx; m[j, :, 4] = t
    return m


def materialize(m, depth, S_big, T, pad, dy, dx):
    """Structured mapping -> flat bit indices for a crop shifted by (dy, dx) inside the padded encoding of side S_big."""
    return (((m[..., 0] * depth + m[..., 1]) * S_big + (m[..., 2] + pad + dy)) * S_big + (m[..., 3] + pad + dx)) * T + m[..., 4]


def compute_addresses(packed, mapping, chunk=256):
    """packed [M, bytes] -> addresses [M, N] (uint8 if n<=8 else uint16)."""
    n = mapping.shape[1]
    dtype = np.uint8 if n <= 8 else np.uint16
    byte_idx = (mapping >> 3); bit_sh = (7 - (mapping & 7)).astype(np.uint8)
    weights = (1 << np.arange(n)[::-1]).astype(np.int64)
    out = np.zeros((packed.shape[0], mapping.shape[0]), dtype)
    t0 = time.time()
    for a in range(0, packed.shape[0], chunk):
        pk = packed[a:a + chunk]
        bits = (pk[:, byte_idx] >> bit_sh) & 1                     # chunk, N, n
        out[a:a + chunk] = (bits.astype(np.int64) * weights).sum(-1)
    log(f"addresses {out.shape} in {time.time()-t0:.0f}s")
    return out


# ----------------------------------------------------------------------------- models
def fit_nb(addr, Y, W, n_addr, alpha=1.0):
    """Per neuron/address/class log-odds from soft labels (memory-lean, per class). Returns table [N, n_addr, 12] float32."""
    M, N = addr.shape
    flat = (np.arange(N, dtype=np.int64)[None, :] * n_addr + addr.astype(np.int64)).reshape(-1)   # M*N int64
    table = np.zeros((N, n_addr, 12), np.float32)
    for c in range(12):
        wp = (Y[:, c] * W[:, c]).astype(np.float32); wn = ((1 - Y[:, c]) * W[:, c]).astype(np.float32)
        pos = np.bincount(flat, weights=np.repeat(wp, N), minlength=N * n_addr).reshape(N, n_addr).astype(np.float32)
        neg = np.bincount(flat, weights=np.repeat(wn, N), minlength=N * n_addr).reshape(N, n_addr).astype(np.float32)
        P = pos.sum(1, keepdims=True); Q = neg.sum(1, keepdims=True)
        pos += alpha; pos /= (P + alpha * n_addr); np.log(pos, out=pos)
        neg += alpha; neg /= (Q + alpha * n_addr); np.log(neg, out=neg)
        pos -= neg; table[:, :, c] = pos
        del pos, neg
    del flat
    return table


def predict_nb(table, addr):
    N = addr.shape[1]
    out = np.zeros((addr.shape[0], 12), np.float32)
    for a in range(0, addr.shape[0], 256):
        ad = addr[a:a + 256].astype(np.int64)
        out[a:a + 256] = table[np.arange(N)[None, :], ad].sum(1)
    return out


def fit_sgd(addr, Y, W, n_addr, addr_val=None, Y_val=None, W_val=None, epochs=10, lr=1e-2, batch=64, seed=0, l2=0.0, gold=None, addr_aug=None, val_aug=None, gold_aug=None):
    """addr_aug: optional [K, M, N] shifted address sets for the training rows (per-sample random shift each step);
       val_aug/gold_aug: optional [K, n, N] for test-time averaging."""
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    M, N = addr.shape; K = 0 if addr_aug is None else addr_aug.shape[0]; rng_aug = np.random.default_rng(seed + 7)
    emb = nn.EmbeddingBag(N * n_addr, 12, mode="mean", sparse=True)
    nn.init.zeros_(emb.weight)
    bias = nn.Parameter(torch.zeros(12))
    opt_s = torch.optim.SparseAdam(list(emb.parameters()), lr=lr)
    opt_d = torch.optim.Adam([bias], lr=lr)
    offs = torch.arange(N, dtype=torch.int64) * n_addr
    Yt, Wt = torch.tensor(Y, dtype=torch.float32), torch.tensor(W, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(ad):
        x = torch.from_numpy(ad.astype(np.int64)) + offs
        return emb(x) + bias

    def predict(A, A_aug=None):
        emb.eval(); out = []
        with torch.no_grad():
            if A_aug is None:
                for a in range(0, A.shape[0], 256): out.append(forward(A[a:a + 256]).numpy())
            else:
                for a in range(0, A.shape[0], 256): out.append(np.mean([forward(A_aug[k, a:a + 256]).numpy() for k in range(A_aug.shape[0])], axis=0))
        emb.train(); return np.concatenate(out)

    hist = []
    for ep in range(epochs):
        perm = np.random.default_rng(seed + ep).permutation(M); tot = 0.0
        for a in range(0, M, batch):
            b = perm[a:a + batch]
            ab = addr[b] if K == 0 else addr_aug[rng_aug.integers(0, K, len(b)), b]
            logits = forward(ab)
            loss = (bce(logits, Yt[b]) * Wt[b]).sum() / Wt[b].sum().clamp(min=1)
            opt_s.zero_grad(); opt_d.zero_grad(); loss.backward(); opt_s.step(); opt_d.step(); tot += loss.item() * len(b)
        rec = dict(epoch=ep + 1, loss=tot / M)
        if addr_val is not None: rec["val_auc"] = macro_auc(Y_val, predict(addr_val, val_aug), W_val)
        if gold is not None: rec["gold_auc"] = macro_auc(gold[1], predict(gold[0], gold_aug), None)
        hist.append(rec); log(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}))
    pred = (lambda A, A_aug=None: predict(A, A_aug)); pred.emb = emb; pred.bias = bias
    return pred, hist


class LUTFunction:
    """Differentiable LUT layer (DWN-style extended finite difference for the input bits)."""
    @staticmethod
    def build():
        import torch
        class F(torch.autograd.Function):
            @staticmethod
            def forward(ctx, bits, table, idx, weights):
                # bits [B, H] float{0,1}; table [N2, A, O]; idx [N2, n2]; weights [n2] powers of two
                x = bits[:, idx]                                        # B, N2, n2
                addr = (x * weights).sum(-1).long()                     # B, N2
                out = table[torch.arange(table.shape[0], device=table.device)[None, :], addr]  # B, N2, O
                ctx.save_for_backward(x, addr, table, idx, weights)
                return out
            @staticmethod
            def backward(ctx, g):                                       # g [B, N2, O]
                x, addr, table, idx, weights = ctx.saved_tensors
                B, N2, n2 = x.shape; ar = torch.arange(N2, device=table.device)[None, :]
                # grad table: scatter-add g at (neuron, addr)
                gt = torch.zeros_like(table)
                gt.index_put_((ar.expand(B, N2).reshape(-1), addr.reshape(-1)), g.reshape(B * N2, -1), accumulate=True)
                # grad bits via finite difference: table[addr with bit j set] - table[addr with bit j clear]
                gb = torch.zeros(B, N2, n2, dtype=g.dtype, device=g.device)
                for j in range(n2):
                    w = int(weights[j]); a1 = addr | w; a0 = addr & ~w
                    diff = table[ar, a1] - table[ar, a0]                 # B, N2, O
                    gb[:, :, j] = (diff * g).sum(-1)
                gbits = torch.zeros(B, ctx.H, dtype=g.dtype, device=g.device)
                gbits.index_add_(1, idx.reshape(-1), gb.reshape(B, -1))
                return gbits, gt, None, None
        return F


def fit_dwn(addr1, Y, W, n_addr1, addr_val=None, Y_val=None, W_val=None, epochs=10, lr=1e-2, batch=64, seed=0, gold=None, n2_neurons=8000, n2_bits=6, ste_slope=4.0):
    """Two-layer WNN: layer-1 tables (precomputed addresses) -> hidden bits (STE) -> layer-2 LUTs (EFD) -> 12 logits."""
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    M, N1 = addr1.shape; A2 = 1 << n2_bits
    t1 = torch.nn.Parameter(torch.randn(N1, n_addr1) * 0.5)
    t2 = torch.nn.Parameter(torch.randn(n2_neurons, A2, 12) * 0.05)
    bias = torch.nn.Parameter(torch.zeros(12))
    idx2 = torch.from_numpy(rng.integers(0, N1, (n2_neurons, n2_bits)).astype(np.int64))
    w2 = torch.tensor([1 << (n2_bits - 1 - j) for j in range(n2_bits)], dtype=torch.float32)
    F = LUTFunction.build()
    opt = torch.optim.Adam([t1, t2, bias], lr=lr)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none"); Yt, Wt = torch.tensor(Y), torch.tensor(W)
    ar1 = torch.arange(N1)[None, :]

    def forward(ad):
        a = torch.from_numpy(ad.astype(np.int64))
        pre = t1[ar1, a]                                                  # B, N1 real
        soft = torch.sigmoid(ste_slope * pre); hard = (pre > 0).float()
        bits = hard + soft - soft.detach()                                # straight-through
        class Ctx: pass
        F.H = N1
        out = F.apply(bits, t2, idx2, w2)                                 # B, N2, 12
        return out.mean(1) + bias
    # attach H (hidden width) to ctx via closure hack: F.forward stores ctx.H
    orig_forward = F.forward
    def fwd(ctx, bits, table, idx, weights):
        ctx.H = bits.shape[1]; return orig_forward(ctx, bits, table, idx, weights)
    F.forward = staticmethod(fwd)

    def predict(A):
        out = []
        with torch.no_grad():
            for a in range(0, A.shape[0], 256): out.append(forward(A[a:a + 256]).numpy())
        return np.concatenate(out)

    hist = []
    for ep in range(epochs):
        perm = np.random.default_rng(seed + ep).permutation(M); tot = 0.0; t0 = time.time()
        for a in range(0, M, batch):
            b = perm[a:a + batch]
            loss = (bce(forward(addr1[b]), Yt[b]) * Wt[b]).sum() / Wt[b].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        rec = dict(epoch=ep + 1, loss=tot / M, sec=round(time.time() - t0, 1))
        if addr_val is not None: rec["val_auc"] = macro_auc(Y_val, predict(addr_val), W_val)
        if gold is not None: rec["gold_auc"] = macro_auc(gold[1], predict(gold[0]), None)
        hist.append(rec); log("DWN", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}))
    return predict, hist


# ----------------------------------------------------------------------------- eval
def macro_auc(Y, P, W=None):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(12):
        m = np.ones(len(Y), bool) if W is None else W[:, c] > 0
        y = (Y[m, c] >= 0.5).astype(int)
        if len(np.unique(y)) < 2: continue
        aucs.append(roc_auc_score(y, P[m, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def per_label_auc(Y, P, W=None):
    from sklearn.metrics import roc_auc_score
    out = {}
    for c, l in enumerate(LABELS):
        m = np.ones(len(Y), bool) if W is None else W[:, c] > 0
        y = (Y[m, c] >= 0.5).astype(int)
        out[l] = round(roc_auc_score(y, P[m, c]), 3) if len(np.unique(y)) == 2 else None
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--weak", required=True); ap.add_argument("--gold", required=True)
    ap.add_argument("--out", default="."); ap.add_argument("--slots", default="0,2,4,1,3")
    ap.add_argument("--depth", type=int, default=16); ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--T", type=int, default=7); ap.add_argument("--neurons", type=int, default=20000)
    ap.add_argument("--nbits", type=int, default=6); ap.add_argument("--window", default="2,6,6")
    ap.add_argument("--model", default="nb", choices=["nb", "sgd", "both", "cnn", "dwn"]); ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--n2", type=int, default=8000); ap.add_argument("--n2bits", type=int, default=6); ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-2); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--nfold_run", type=int, default=1, help="how many folds to actually run")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pool", type=int, default=3, help="192/pool then center-crop to --size")
    ap.add_argument("--scales", default="", help="comma list of pool factors, e.g. 3,2 (multi-scale; overrides --pool)")
    ap.add_argument("--diffbits", type=int, default=0, help="extra sign-of-difference bit planes per pixel (0,4,6)")
    ap.add_argument("--shifts", type=int, default=0, help="K shifted address sets for augmentation/TTA (0=off)"); ap.add_argument("--pad", type=int, default=4)
    ap.add_argument("--mask_band", type=float, default=0.1, help="cells with |y-0.5| < band are unlabelled (weight 0)")
    ap.add_argument("--final", action="store_true", help="train on ALL labelled studies (weak + gold) and export model.npz")
    ap.add_argument("--save_addr", default="", help="npz path to cache packed bits + addresses")
    args = ap.parse_args(argv)
    global POOL, DIFFBITS, SCALES; POOL = args.pool; DIFFBITS = args.diffbits
    SCALES = [int(x) for x in args.scales.split(",")] if args.scales else None
    os.makedirs(args.out, exist_ok=True)
    slots = [int(x) for x in args.slots.split(",")]; window = tuple(int(x) for x in args.window.split(","))
    pad = args.pad if args.shifts > 0 else 0
    n_pseudo_slots = len(SCALES or [POOL]) * len(slots)
    thresholds = np.linspace(0, 256, args.T + 2)[1:-1].astype(np.float32)   # e.g. T=7 -> 32..224

    vols, studies = load_cache(args.cache)
    if args.model == "cnn":
        X = pool_all(vols, slots, args.depth, args.size, args.workers); log(f"pooled {X.shape} {X.nbytes/1e9:.1f} GB")
        packed, n_bits, addr, n_addr = None, 0, None, 0
    elif args.save_addr and os.path.exists(args.save_addr):
        z = np.load(args.save_addr); packed, n_bits = z["packed"], int(z["n_bits"]); log("loaded packed bits from", args.save_addr)
    else:
        packed, n_bits = encode_all(vols, slots, args.depth, args.size + 2 * pad, thresholds, args.workers)
        if args.save_addr: np.savez(args.save_addr, packed=packed, n_bits=n_bits)
    if args.model != "cnn":
        log(f"bits/study {n_bits:,}  packed {packed.nbytes/1e6:.0f} MB")
        TP = args.T + args.diffbits   # planes per pixel
        mstruct = make_mapping(args.neurons, args.nbits, list(range(n_pseudo_slots)), args.depth, args.size, TP, window, args.seed)
        S_big = args.size + 2 * pad
        rng_s = np.random.default_rng(args.seed + 1)
        offsets = [(0, 0)]
        while len(offsets) < args.shifts:
            o = tuple(int(v) for v in rng_s.integers(-pad, pad + 1, 2))
            if o not in offsets: offsets.append(o)
        addr_sets = [compute_addresses(packed, materialize(mstruct, args.depth, S_big, TP, pad, dy, dx)) for dy, dx in offsets]
        addr = addr_sets[0]; addr_all = np.stack(addr_sets) if len(addr_sets) > 1 else None
        log(f"shift offsets {offsets}")
        n_addr = 1 << args.nbits

    weak = pd.read_csv(args.weak).set_index("StudyInstanceUID")[LABELS]
    gold = pd.read_csv(args.gold).set_index("StudyInstanceUID")[LABELS]
    sidx = {s: i for i, s in enumerate(studies)}
    weak = weak[weak.index.isin(sidx)]; gold = gold[gold.index.isin(sidx)]
    gold_rows = np.array([sidx[s] for s in gold.index], dtype=np.int64); train_pool = weak.index[~weak.index.isin(gold.index)]
    Y = weak.loc[train_pool].values.astype(np.float32); W = (np.abs(Y - 0.5) >= args.mask_band).astype(np.float32)
    rows = np.array([sidx[s] for s in train_pool])
    log(f"train pool {len(rows)} studies, gold {len(gold_rows)}, label coverage {W.mean():.2f}")

    if args.final:
        assert args.model == "sgd" and addr_all is None, "final export supports --model sgd without --shifts"
        Yall = np.concatenate([Y, gold.values.astype(np.float32)]); Wall = np.concatenate([W, np.ones((len(gold_rows), 12), np.float32)])
        rows_all = np.concatenate([rows, gold_rows])
        log(f"FINAL: training on {len(rows_all)} studies for {args.epochs} epochs")
        predict, hist = fit_sgd(addr[rows_all], Yall, Wall, n_addr, epochs=args.epochs, lr=args.lr, batch=args.batch, seed=args.seed)
        table = predict.emb.weight.detach().numpy().reshape(args.neurons, n_addr, 12).astype(np.float16)
        cfg = dict(slots=slots, depth=args.depth, size=args.size, pool=args.pool, scales=SCALES, T=args.T, diffbits=args.diffbits,
                   nbits=args.nbits, neurons=args.neurons, window=list(window), seed=args.seed, thresholds=thresholds.tolist(), n_pseudo_slots=n_pseudo_slots)
        np.savez(os.path.join(args.out, "model.npz"), config=json.dumps(cfg), mstruct=mstruct, table=table, bias=predict.bias.detach().numpy())
        log(f"saved model.npz: table {table.shape} {table.nbytes/1e6:.0f} MB")
        json.dump({"args": vars(args), "hist": hist}, open(os.path.join(args.out, "results.json"), "w"), indent=1)
        return

    rng = np.random.default_rng(args.seed); fold_of = rng.integers(0, args.folds, len(rows))
    results = {"args": vars(args), "folds": []}
    for f in range(min(args.folds, args.nfold_run)):
        tr, va = rows[fold_of != f], rows[fold_of == f]
        Ytr, Wtr, Yva, Wva = Y[fold_of != f], W[fold_of != f], Y[fold_of == f], W[fold_of == f]
        rec = {"fold": f, "n_train": int(len(tr)), "n_val": int(len(va))}
        if args.model in ("nb", "both"):
            t0 = time.time(); table = fit_nb(addr[tr], Ytr, Wtr, n_addr, args.alpha)
            Pva, Pg = predict_nb(table, addr[va]), predict_nb(table, addr[gold_rows]) if len(gold_rows) else None
            rec["nb"] = dict(fit_s=round(time.time() - t0, 1), val_auc=macro_auc(Yva, Pva, Wva), val_per_label=per_label_auc(Yva, Pva, Wva))
            if Pg is not None and len(gold_rows) > 5: rec["nb"]["gold_auc"] = macro_auc(gold.values, Pg); rec["nb"]["gold_per_label"] = per_label_auc(gold.values, Pg)
            log("NB", json.dumps({k: v for k, v in rec["nb"].items() if "per_label" not in k}))
        if args.model == "cnn":
            g = (X[gold_rows], gold.values.astype(np.float32)) if len(gold_rows) > 5 else None
            predict, hist = fit_cnn(X[tr], Ytr, Wtr, X[va], Yva, Wva, args.epochs, args.lr, args.batch, args.seed, gold=g, width=args.width)
            Pva = predict(X[va]); rec["cnn"] = dict(hist=hist, val_auc=macro_auc(Yva, Pva, Wva), val_per_label=per_label_auc(Yva, Pva, Wva))
            if g is not None: Pg = predict(X[gold_rows]); rec["cnn"]["gold_auc"] = macro_auc(gold.values, Pg); rec["cnn"]["gold_per_label"] = per_label_auc(gold.values, Pg)
        if args.model == "dwn":
            g = (addr[gold_rows], gold.values.astype(np.float32)) if len(gold_rows) > 5 else None
            predict, hist = fit_dwn(addr[tr], Ytr, Wtr, n_addr, addr[va], Yva, Wva, args.epochs, args.lr, args.batch, args.seed, gold=g, n2_neurons=args.n2, n2_bits=args.n2bits)
            Pva = predict(addr[va]); rec["dwn"] = dict(hist=hist, val_auc=macro_auc(Yva, Pva, Wva), val_per_label=per_label_auc(Yva, Pva, Wva))
            if g is not None: Pg = predict(addr[gold_rows]); rec["dwn"]["gold_auc"] = macro_auc(gold.values, Pg); rec["dwn"]["gold_per_label"] = per_label_auc(gold.values, Pg)
        if args.model in ("sgd", "both"):
            g = (addr[gold_rows], gold.values.astype(np.float32)) if len(gold_rows) > 5 else None
            aug = dict(addr_aug=addr_all[:, tr], val_aug=addr_all[:, va], gold_aug=(addr_all[:, gold_rows] if g is not None else None)) if addr_all is not None else {}
            predict, hist = fit_sgd(addr[tr], Ytr, Wtr, n_addr, addr[va], Yva, Wva, args.epochs, args.lr, args.batch, args.seed, gold=g, **aug)
            Pva = predict(addr[va], aug.get("val_aug")); rec["sgd"] = dict(hist=hist, val_auc=macro_auc(Yva, Pva, Wva), val_per_label=per_label_auc(Yva, Pva, Wva))
            if g is not None: Pg = predict(addr[gold_rows], aug.get("gold_aug")); rec["sgd"]["gold_auc"] = macro_auc(gold.values, Pg); rec["sgd"]["gold_per_label"] = per_label_auc(gold.values, Pg)
        results["folds"].append(rec)
        json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    log("DONE", json.dumps([{k: (v.get("val_auc") if isinstance(v, dict) else v) for k, v in r.items() if k in ("fold", "nb", "sgd", "cnn", "dwn")} for r in results["folds"]]))
    return results


if __name__ == "__main__":
    main()
