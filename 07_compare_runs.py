#!/usr/bin/env python
"""Step 07: end-to-end table (EM, SM10/20/50/90) over all shards of one or more run folders, and an exact
McNemar test between two runs on the same questions.

    python 07_compare_runs.py table results/search_o1_bm25d/*/
    python 07_compare_runs.py mcnemar results/search_o1_k0.9_b0.4/plain/s10_t15 results/search_o1_k0.9_b0.4/div/s10_t15

This file only gives the step a number. It runs src/compare_runs.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "compare_runs.py")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
