#!/usr/bin/env python
"""Step 05: as step 04, plus --prf_feedback articles: PRF whose feedback set is the best passage of
each of the top-d DISTINCT articles ("article feedback"). Used for the tuned BM25d (0.9, 0.4) runs.

    python 05_run_search_o1_article_prf.py --bm25_k1 0.9 --bm25_b 0.4 --dedup_articles \
        --prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.8 --prf_term_select rm3_idf --prf_feedback articles ...

This file only gives the step a number. It runs src/run_search_o1_divprf.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "run_search_o1_divprf.py")
sys.path.insert(0, os.path.join(REPO, "src"))
# Search-o1's own helper modules (prompts.py, evaluate.py, bing_search.py, utils/, lcb_runner/).
# On the cluster: the existing Search-o1 clone. Elsewhere: ./setup_search_o1.sh puts them in third_party/.
SO1 = os.environ.get("SEARCH_O1_SCRIPTS", os.path.join(REPO, "third_party", "Search-o1", "scripts"))
if not os.path.exists(os.path.join(SO1, "prompts.py")):
    sys.exit(f"Search-o1 helper modules not found in {SO1}: set SEARCH_O1_SCRIPTS or run ./setup_search_o1.sh")
sys.path.append(SO1)
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
