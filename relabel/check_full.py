"""Validate .work/relabel/full/out_NN.json against batch_NN.json: every id exactly once, the twelve keys, values in [0, 1],
no degenerate batch (most rows identical). usage: python check_full.py  -> prints done / bad / missing batch numbers."""
import json, glob, os, re
L = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
     "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "full")
ok, bad, missing = [], [], []
for bf in sorted(glob.glob(os.path.join(D, "batch_*.json"))):
    n = re.search(r"batch_(\d+)", bf).group(1); of = os.path.join(D, f"out_{n}.json")
    if not os.path.exists(of): missing.append(n); continue
    try:
        ids = [x["i"] for x in json.load(open(bf))]; out = json.load(open(of))
        got = [x["i"] for x in out]
        assert sorted(got) == sorted(ids), f"ids {len(set(got) & set(ids))}/{len(ids)} matched, {len(got)} rows"
        for x in out:
            assert set(x["labels"]) == set(L), f"keys {sorted(set(x['labels']) ^ set(L))}"
            assert all(0 <= float(v) <= 1 for v in x["labels"].values()), "value out of [0,1]"
        rows = [tuple(x["labels"][k] for k in L) for x in out]
        assert len(set(rows)) > len(rows) // 2, f"degenerate: {len(set(rows))} distinct rows of {len(rows)}"
        ok.append(n)
    except Exception as e:
        bad.append(f"{n} ({str(e)[:80]})")
print(f"ok {len(ok)}, bad {len(bad)}, missing {len(missing)} of {len(ok) + len(bad) + len(missing)}")
if bad: print("BAD:", "; ".join(bad))
if missing: print("missing:", " ".join(missing))
