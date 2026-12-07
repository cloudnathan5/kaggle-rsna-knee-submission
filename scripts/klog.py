"""Print a Kaggle kernel's latest run log (filtered). usage: uv run python scripts/klog.py <owner/kernel> [grep-regex]"""
import sys, os, json, glob, re, subprocess, tempfile
ref = sys.argv[1]; pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
env = dict(os.environ, KAGGLE_API_TOKEN=os.environ.get("KAGGLE_API_TOKEN") or os.environ["KAGGLE_API_KEY"])
d = tempfile.mkdtemp()
subprocess.run(["uvx", "kaggle", "kernels", "output", ref, "-p", d, "--file-pattern", r".*\.log$", "-o", "-q"], env=env, capture_output=True, text=True)
for f in glob.glob(d + "/*.log"):
    for e in json.load(open(f)):
        t = e.get("data", "")
        if not t or "SyntaxWarning" in t or "re.sub(" in t or "NbConvert" in t: continue
        if pat is None or pat.search(t): print(t, end="")
