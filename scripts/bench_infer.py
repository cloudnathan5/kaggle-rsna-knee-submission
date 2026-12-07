"""Forward-only throughput (fp16, eval, batch = one study = 80 windows at 256 px) per backbone, to compare inference cost of a
candidate member against the mix8 families. The ratio transfers to the T4 better than absolute numbers do.
usage: python scripts/bench_infer.py effb0 convnext_t effv2s resnet50 coatnet2"""
import sys, time, torch
sys.path.insert(0, "scripts"); from train_local import make_backbone
torch.backends.cudnn.benchmark = True
for arch in sys.argv[1:]:
    for cl in (True, False):
        bb = make_backbone(arch, False, 256).cuda().eval().half()
        x = torch.randn(80, 3, 256, 256, device="cuda").half()
        if cl: bb = bb.to(memory_format=torch.channels_last); x = x.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            for _ in range(5): bb(x)
            torch.cuda.synchronize(); t = time.time(); n = 30
            for _ in range(n): bb(x)
            torch.cuda.synchronize(); dt = (time.time() - t) / n
        print(f"{arch:12s} cl={cl!s:5s} {dt*1000:7.1f} ms/study  {80/dt:7.0f} img/s", flush=True)
