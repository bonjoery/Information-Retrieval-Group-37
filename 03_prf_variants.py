#!/usr/bin/env python
"""Step 03: PRF variants on a BM25 base: passage feedback ("psg") vs article feedback ("ent" = best
passage of each of the top-d distinct articles), RM3-IDF term selection, plus fusion variants; paired
t-tests with Holm-Bonferroni.

    python 03_prf_variants.py run --index IDX --queries Q --qrels R --out_dir D --bm25_k1 0.9 --bm25_b 0.4 \
        --grid "psg:rm3idf:10:20:0.8,ent:rm3idf:10:20:0.8" [--shard 0 --nshards 2]
    python 03_prf_variants.py merge D
    python 03_prf_variants.py table D --metric entity_dedup@100
    python 03_prf_variants.py ttest D/bm25.json D/ent_rm3idf_d10_t20_w0.8_prf.json

This file only gives the step a number. It runs src/prf_plus.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "prf_plus.py")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
