"""
soft_match.py: EM and Soft Match (SM10/20/50/90, as in the TRQA paper Table 8) for Search-o1 output files.
A prediction is SM-X% correct if |pred - gold| <= X% of |gold|.

    python soft_match.py run1/test.*.json [more files ...]          # one combined score (e.g. all shards)
"""
import json
import re
import sys


def number(s):
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[0]) if m else None


def gold_of(a):
    if isinstance(a, list):
        a = a[0]
    if isinstance(a, str) and a.startswith("["):
        a = a.strip("[]'\" ")
    return float(a)


rows = []
for path in sys.argv[1:]:
    if path.endswith(("metrics.json", "info_extract.json")):
        continue
    with open(path) as f:
        rows += json.load(f)
n = len(rows)
em, no_num, sm = 0, 0, {10: 0, 20: 0, 50: 0, 90: 0}
for x in rows:
    g, p = gold_of(x["answer"]), number(x.get("Pred_Answer"))
    if p is None:
        no_num += 1
        continue
    em += abs(p - g) < 1e-9
    for t in sm:
        sm[t] += abs(p - g) <= t / 100 * abs(g)
print(f"{n} questions ({no_num} without a numeric answer)")
print("EM " + f"{100 * em / n:.2f}  " + "  ".join(f"SM{t} {100 * v / n:.2f}" for t, v in sm.items()))
print("paper Table 8 (Search-o1, Qwen2.5-7B + E5, partial corpus): EM 5.48  SM10 16.77  SM20 19.31  SM50 29.09  SM90 49.20")
