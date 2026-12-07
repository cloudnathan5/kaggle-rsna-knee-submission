"""Label knee MRI reports with a local OpenAI-compatible LLM server (vLLM serving Qwen3.8-27B on :8011).
Same criteria and guidance as the Claude pilots. One report per request, concurrent.

usage:
  uv run python scripts/qwen_label.py --in .work/relabel/pilot_reports.jsonl --out .work/relabel/pilot_labels_qwen_think.csv --think
  uv run python scripts/qwen_label.py --in <reports.jsonl> --out <labels.csv> [--think] [--concurrency 32] [--resume]
Input jsonl rows: {"id": ..., "report": ...}. Output CSV: id + 12 label probabilities (resumable: rows already in --out are skipped).
"""
import argparse, json, os, re, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
HERE = os.path.dirname(os.path.abspath(__file__))
CRITERIA = open(os.path.join(HERE, "..", ".work", "relabel", "criteria.txt")).read()

GUIDANCE = """For the report and every finding, output the probability (0.00-1.00, two decimals) that the reference standard marks the finding POSITIVE under the official criteria. Guidance:
- Apply the thresholds in the criteria exactly: borderline or "on the fence" findings are negative; ACL/MCL require high-grade partial or complete tears (sprain, mucoid degeneration, thickening = low probability); meniscus requires a tear reaching the surface or morphologic abnormality (intrasubstance degeneration / grade 1-2 signal = low); OA requires high-grade (>50% thickness) cartilage loss over roughly >=1 cm in that compartment - map terms like "chondromalacia grade III-IV", "full-thickness cartilage defect", "severe/advanced chondropathy", "bone-on-bone", "denuded" to high, and "grade I-II", "fissuring", "mild chondropathy", "thinning" to low-moderate; Effusion and Baker's cyst require moderate or large (small/trace/minimal = low); Contusion is bone-marrow edema-like signal from impact without a fracture line (degenerative subchondral edema next to cartilage loss is NOT a contusion; "bone bruise", "kissing contusions", "pivot-shift pattern" are); Fracture is an acute cortical break or fracture line (includes impaction fractures, osteochondral fractures, Segond, avulsion, subchondral insufficiency fracture with a fracture line; old/healed fractures are negative).
- Reports often do not mention a finding. When a report is silent, do NOT default to 0.5: estimate from indirect evidence and clinical knowledge. Examples: radiologists under-report synovitis - a moderate/large effusion, effusion with debris or synovial thickening, Hoffa fat-pad oedema, inflammatory/degenerative arthropathy, or a Baker's cyst raise synovitis probability, while a "normal" study lowers it; an ACL tear with pivot-shift contusions raises contusion probability; a report that systematically describes ligaments/menisci as intact makes an unmentioned tear unlikely. Use your judgement about what an expert re-reading the images would call.
- Spread your probabilities to reflect confidence (scoring is ranking-based per finding across many reports)."""

SYSTEM = ("You are a musculoskeletal radiologist converting a free-text knee MRI report (any language; read it in the original language) "
          "into probabilities for 12 findings, to match an expert image-based reference standard.\n\nOFFICIAL CRITERIA:\n" + CRITERIA + "\n\n" + GUIDANCE +
          "\n\nAnswer with a single JSON object whose keys are exactly: " + json.dumps(LABELS) + " and whose values are numbers in [0,1].")

SCHEMA = {"type": "object", "properties": {l: {"type": "number", "minimum": 0, "maximum": 1} for l in LABELS}, "required": LABELS, "additionalProperties": False}


def call(url, model, report, think, max_tokens):
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "REPORT:\n" + report}],
            "max_tokens": max_tokens, "temperature": 0.6 if think else 0.2, "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    if not think:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "labels", "schema": SCHEMA}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    text = out["choices"][0]["message"].get("content") or ""
    usage = out.get("usage", {})
    return text, usage


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = re.findall(r"\{[^{}]*\}", text, flags=re.S)
    for b in reversed(blocks):
        try:
            d = json.loads(b)
            if all(l in d for l in LABELS):
                return [min(1.0, max(0.0, float(d[l]))) for l in LABELS]
        except Exception:
            continue
    raise ValueError("no valid JSON with all labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8011"); ap.add_argument("--model", default="qwen38-27b")
    ap.add_argument("--think", action="store_true"); ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max_tokens", type=int, default=0); ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    max_tokens = args.max_tokens or (6000 if args.think else 400)
    rows = [json.loads(l) for l in open(args.inp)]
    done = set()
    if os.path.exists(args.out):
        done = {l.split(",", 1)[0] for l in open(args.out).read().splitlines()[1:] if l}
    else:
        open(args.out, "w").write("id," + ",".join(LABELS) + "\n")
    todo = [r for r in rows if str(r["id"]) not in done]
    print(f"{len(rows)} reports, {len(done)} already labelled, {len(todo)} to do; think={args.think}", flush=True)
    lock = threading.Lock(); stats = {"ok": 0, "fail": 0, "tok": 0}; t0 = time.time()

    def work(r):
        last = None
        for attempt in range(args.retries):
            try:
                text, usage = call(args.url, args.model, str(r["report"]), args.think, max_tokens)
                vals = parse(text)
                return r["id"], vals, usage.get("completion_tokens", 0)
            except Exception as e:
                last = e
        raise RuntimeError(f"{r['id']}: {last}")

    with ThreadPoolExecutor(args.concurrency) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for f in as_completed(futs):
            try:
                rid, vals, ntok = f.result()
                with lock:
                    with open(args.out, "a") as fh: fh.write(str(rid) + "," + ",".join(f"{v:.2f}" for v in vals) + "\n")
                    stats["ok"] += 1; stats["tok"] += ntok
            except Exception as e:
                stats["fail"] += 1; print("FAIL", str(e)[:200], flush=True)
            n = stats["ok"] + stats["fail"]
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)}  ok {stats['ok']} fail {stats['fail']}  {el/60:.1f} min  {stats['tok']/max(el,1):.0f} gen tok/s  eta {(len(todo)-n)*el/max(n,1)/60:.1f} min", flush=True)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()
