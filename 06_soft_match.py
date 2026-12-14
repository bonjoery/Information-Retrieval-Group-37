#!/usr/bin/env python
"""Step 06: EM and Soft Match SM10/20/50/90 (TRQA paper Table 8 metrics) of Search-o1 output files.

    python 06_soft_match.py RUN/shard*/download/test.*.json

This file only gives the step a number. It runs src/soft_match.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "soft_match.py")
sys.path.insert(0, os.path.join(REPO, "src"))
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
