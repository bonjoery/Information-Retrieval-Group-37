"""
compare_runs.py: end-to-end scores (EM, SM10/20/50/90) of Search-o1 runs over all shards, and a
McNemar test between two runs on the same questions.

A "run folder" is e.g. results/search_o1_bm25d/s10_t15 ; it reads every
<run folder>/shard*/download/test.*.json (not the metrics / info_extract files).

    # one line per run folder + the winner (default: highest average of EM and the four SMs)
    python scripts/compare_runs.py table results/search_o1_bm25d/*/
    python scripts/compare_runs.py table results/search_o1_bm25d/*/ --metric sm50

    # McNemar per question: is B right on different questions than A more often than chance?
    python scripts/compare_runs.py mcnemar results/search_o1_bm25d/s10_t15 results/search_o1_bm25d_prf/s10_t15
"""
import argparse
import glob
import json
import math
import os
import re

METRICS = ["em", "sm10", "sm20", "sm50", "sm90"]


def number(s):
    m = re.findall(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m[0]) if m else None


def gold_of(a):
    if isinstance(a, list):
        a = a[0]
    if isinstance(a, str) and a.startswith("["):
        a = a.strip("[]'\" ")
    return float(a)


def correct(x):
    """{metric: 0/1} for one question."""
    g, p = gold_of(x["answer"]), number(x.get("Pred_Answer"))
    if p is None:
        return {m: 0 for m in METRICS}
    out = {"em": int(abs(p - g) < 1e-9)}
    for t in (10, 20, 50, 90):
        out[f"sm{t}"] = int(abs(p - g) <= t / 100 * abs(g))
    return out


def load_run(folder):
    """{question id: {metric: 0/1}} over all shards (a later file overrides an earlier one)."""
    files = sorted(f for f in glob.glob(os.path.join(folder, "shard*", "download", "test.*.json"))
                   if not f.endswith(("metrics.json", "info_extract.json")))
    per_q = {}
    for f in files:
        with open(f) as fh:
            for x in json.load(fh):
                per_q[str(x["id"])] = correct(x)
    return per_q, len(set(os.path.basename(os.path.dirname(os.path.dirname(f))) for f in files))


def table(folders, metric):
    rows = []
    for folder in folders:
        per_q, n_shards = load_run(folder)
        if not per_q:
            print(f"(no results in {folder})")
            continue
        sc = {m: 100 * sum(v[m] for v in per_q.values()) / len(per_q) for m in METRICS}
        sc["avg"] = sum(sc[m] for m in METRICS) / len(METRICS)
        rows.append((folder.rstrip("/"), len(per_q), n_shards, sc))
    print(f"{'run':55s}{'questions':>10s}{'shards':>7s}" + "".join(f"{m.upper():>8s}" for m in METRICS + ['avg']))
    for name, n, s, sc in rows:
        print(f"{name[-54:]:55s}{n:10d}{s:7d}" + "".join(f"{sc[m]:8.2f}" for m in METRICS + ["avg"]))
    print("paper Table 8 (Search-o1 + E5): EM 5.48  SM10 16.77  SM20 19.31  SM50 29.09  SM90 49.20")
    if rows:
        best = max(rows, key=lambda r: r[3][metric])
        print(f"\nBEST by {metric}: {best[0]}")
        m = re.search(r"s(\d+)_t(\d+)", best[0])
        if m:
            print(f"-> sbatch --array=1-9%3 joery_so1_bm25d_prf.sh {m.group(1)} {m.group(2)}")


def mcnemar(a_folder, b_folder):
    a, _ = load_run(a_folder)
    b, _ = load_run(b_folder)
    qs = sorted(set(a) & set(b))
    print(f"A = {a_folder}\nB = {b_folder}\n{len(qs)} questions in both "
          f"(A has {len(a)}, B has {len(b)})\n")
    print(f"{'metric':8s}{'A':>8s}{'B':>8s}{'only A':>8s}{'only B':>8s}{'p (exact McNemar)':>20s}")
    for m in METRICS:
        only_a = sum(a[q][m] and not b[q][m] for q in qs)
        only_b = sum(b[q][m] and not a[q][m] for q in qs)
        n, k = only_a + only_b, min(only_a, only_b)
        # exact two-sided binomial test on the disagreeing questions
        p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
        acc_a = 100 * sum(a[q][m] for q in qs) / len(qs)
        acc_b = 100 * sum(b[q][m] for q in qs) / len(qs)
        print(f"{m.upper():8s}{acc_a:8.2f}{acc_b:8.2f}{only_a:8d}{only_b:8d}{p:20.4f}{'  *' if p < 0.05 else ''}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("folders", nargs="+")
    t.add_argument("--metric", default="avg", choices=METRICS + ["avg"])
    mc = sub.add_parser("mcnemar")
    mc.add_argument("a")
    mc.add_argument("b")
    args = p.parse_args()
    if args.cmd == "table":
        table(args.folders, args.metric)
    else:
        mcnemar(args.a, args.b)


if __name__ == "__main__":
    main()
