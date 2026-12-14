#!/usr/bin/env python
"""Step 00 (helper, NOT part of the runs in the paper): make a decrypted copy of the TRQA-Wiki2 test
queries and split it into shards for the Search-o1 jobs.

The TRQA files are encrypted against web crawling. Every encrypted row carries a public "canary"
string; the plaintext is  base64decode(field) XOR sha256(canary) repeated  (see decrypt() in
src/eval_recall.py, which this script reuses). No password or key is needed beyond the files themselves.

For the paper we used copies that already existed on the cluster:
    users/jkampman/Search-o1/data/test_queries_wiki2.jsonl     (decrypted test queries, 1258 rows)
    users/jkampman/shards/wiki2_test_shard00.jsonl ... 08.jsonl (9 shards of that file)
This script rebuilds equivalent files from the shared (encrypted) download. Compare them with the
cluster copies before relying on them, e.g.  cmp out/test_queries_wiki2.jsonl $ROOT/Search-o1/data/...

    python 00_prepare_queries.py ENCRYPTED_test_queries_wiki2.jsonl OUT_DIR [--shards 9]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from eval_recall import maybe_decrypt  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("queries")
    p.add_argument("out_dir")
    p.add_argument("--shards", type=int, default=9)
    a = p.parse_args()

    rows = []
    with open(a.queries, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            canary = r.get("canary", "")
            q = maybe_decrypt(r["question"], canary)
            ans = r["answer"]
            if isinstance(ans, str):
                ans = maybe_decrypt(ans, canary)
                try:
                    ans = float(ans)
                except ValueError:
                    pass
            rows.append({"id": r["id"], "question": q, "answer": ans})

    os.makedirs(a.out_dir, exist_ok=True)
    full = os.path.join(a.out_dir, "test_queries_wiki2.jsonl")
    with open(full, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} queries -> {full}")

    size = math.ceil(len(rows) / a.shards)
    for i in range(a.shards):
        part = rows[i * size:(i + 1) * size]
        path = os.path.join(a.out_dir, f"wiki2_test_shard{i:02d}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {len(part):4d} -> {path}")


if __name__ == "__main__":
    main()
