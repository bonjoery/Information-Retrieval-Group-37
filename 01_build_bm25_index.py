#!/usr/bin/env python
"""Step 01: build the BM25 index (bm25s, lucene BM25, k1=1.5, b=0.75; lowercase, English stopwords,
Snowball stemmer) over the partial TRQA Wikipedia corpus (5,910,177 passages).

    python 01_build_bm25_index.py build            # writes ./wiki_index_bm25/ (run ONCE, CPU, large RAM)
    python 01_build_bm25_index.py "a test query"   # top-5 passages for a query

k1/b are NOT fixed at index time: src/bm25_params.py rescores the stored index to any (k1, b).

This file only gives the step a number. It runs src/bm25.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "bm25.py")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
