"""Label knee MRI reports with an OpenAI-compatible endpoint (NVIDIA NIM) using the same host criteria Opus got.
usage: python glm_label.py <model> <uids.txt> <out.jsonl> [workers]
Reads reports from .work/comp/train.csv, appends one JSON line per study to out.jsonl (resumable)."""
import os, sys, json, re, time, concurrent.futures as cf
import pandas as pd, requests

L = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
     "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
HERE = os.path.dirname(os.path.abspath(__file__))
crit = open(os.path.join(HERE, "CRITERIA.md")).read()
crit = crit.split("## Input")[0]          # drop the batch-file / output-file mechanics meant for the subagents
SYSTEM = crit + """
## Output format for this request
You will receive ONE report. Reply with ONLY a JSON object mapping each of these twelve keys to a probability in [0, 1]:
""" + json.dumps(L) + "\nNo prose, no markdown fences."

model, uid_file, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
key = os.environ["NVIDIA_API_KEY"]
reports = pd.read_csv(".work/comp/train.csv").set_index("StudyInstanceUID")["Report"].fillna("")
uids = [u.strip() for u in open(uid_file) if u.strip()]
done = set()
if os.path.exists(out_path):
    done = {json.loads(l)["uid"] for l in open(out_path) if l.strip()}
todo = [u for u in uids if u not in done]
print(f"{len(uids)} requested, {len(done)} already done, {len(todo)} to go", flush=True)

def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    d = json.loads(m.group(0))
    return {k: float(min(1.0, max(0.0, float(d[k])))) for k in L}

def one(u):
    body = {"model": model, "temperature": 0.0, "max_tokens": 8192,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": reports[u]}]}
    for attempt in range(5):
        try:
            r = requests.post("https://integrate.api.nvidia.com/v1/chat/completions",
                              headers={"Authorization": f"Bearer {key}"}, json=body, timeout=300)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1)); continue
            r.raise_for_status(); j = r.json()
            msg = j["choices"][0]["message"]
            labels = parse(msg.get("content") or "")
            return dict(uid=u, labels=labels, usage=j.get("usage", {}))
        except Exception as e:
            err = str(e)[:200]; time.sleep(3 * (attempt + 1))
    return dict(uid=u, error=err)

t0 = time.time(); n = 0
with open(out_path, "a") as f, cf.ThreadPoolExecutor(workers) as ex:
    for res in ex.map(one, todo):
        f.write(json.dumps(res) + "\n"); f.flush(); n += 1
        if n % 10 == 0 or "error" in res:
            print(f"{n}/{len(todo)}  {time.time()-t0:.0f}s" + (f"  ERROR {res['uid'][-8:]}: {res['error']}" if "error" in res else ""), flush=True)
print(f"done {n} in {time.time()-t0:.0f}s", flush=True)
