#!/usr/bin/env python
"""Step 08 (added when packaging the repo): significance stars of the BM25d table (tab:BM25d).

Every BM25d row (entity_dedup@k of a run) is compared with plain BM25 (1.2, 0.75) (entity@k of
results/test/k1.2_bm25.json) per query, with a two-sided paired t-test. Holm-Bonferroni is applied
over all rows and depths of the table together.

    python 08_ttest_bm25d_vs_bm25.py results/test/k1.2_bm25.json \
        results/test/k1.2_bm25.json results/test/bm25_k0.6_b0.4.json results/test/bm25_k0.82_b0.68.json \
        results/test/bm25_k0.9_b0.4.json results/test/bm25_k4.46_b0.82.json
"""
import json
import os
import sys

from scipy.stats import ttest_rel

KS = [3, 10, 100, 1000]


def main():
    base_path, runs = sys.argv[1], sys.argv[2:]
    base = json.load(open(base_path))["per_query"]
    rows = []
    for path in runs:
        run = json.load(open(path))["per_query"]
        qs = sorted(set(base) & set(run))
        for k in KS:
            a = [base[q][f"entity@{k}"] for q in qs]
            b = [run[q][f"entity_dedup@{k}"] for q in qs]
            p = ttest_rel(b, a).pvalue if any(x != y for x, y in zip(a, b)) else 1.0
            rows.append([os.path.basename(path), k, 100 * sum(a) / len(qs), 100 * sum(b) / len(qs), p])
    order = sorted(range(len(rows)), key=lambda i: rows[i][4])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[i][4]))
        rows[i].append(running)
    print(f"A = BM25 entity@k ({base_path}), B = BM25d entity_dedup@k; Holm over all {len(rows)} tests")
    print(f"{'B run':32s}{'k':>6s}{'A':>8s}{'B':>8s}{'p':>10s}{'p_holm':>10s}")
    for name, k, a, b, p, ph in rows:
        print(f"{name:32s}{k:6d}{a:8.2f}{b:8.2f}{p:10.4f}{ph:10.4f}{'  *' if ph < 0.05 else ''}")


if __name__ == "__main__":
    main()
