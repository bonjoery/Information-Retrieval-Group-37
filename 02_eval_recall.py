#!/usr/bin/env python
"""Step 02: retrieval-only evaluation (no LLM): entity Recall@3/10/100/1000 of BM25, BM25d
(entity_dedup = one passage per article) and BM25(+d) with PRF (RM3, RM3-IDF, Rocchio) on TRQA-Wiki2.

    python 02_eval_recall.py --index IDX --queries Q --qrels QRELS --bm25_k1 1.2 --bm25_b 0.75 --out results/test/k1.2_bm25.json
    python 02_eval_recall.py ... --prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.8 --prf_term_select rm3_idf --out ...
    python 02_eval_recall.py summarize results/kb_val --metric entity@100
    python 02_eval_recall.py compare A.json B.json          # paired t-tests per k

entity@k = "BM25" rows, entity_dedup@k = "BM25d" rows in the paper. Encrypted TRQA files are decrypted on the fly.

This file only gives the step a number. It runs src/eval_recall.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "eval_recall.py")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
