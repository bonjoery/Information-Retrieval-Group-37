#!/usr/bin/env python
"""Step 04: end-to-end Search-o1 + Qwen2.5-7B-Instruct with our BM25 as the search engine.
Options on top of Search-o1: --bm25_k1/--bm25_b (rescoring), --dedup_articles (BM25d: top-k = k distinct
articles), --prf_fb_docs/--prf_fb_terms/--prf_weight/--prf_term_select (passage-feedback PRF).
Every retrieval setting gets its own runs_prf/<tag>/ folder (own search cache + outputs) under --run_root.

    python 04_run_search_o1.py --bm25_k1 1.2 --bm25_b 0.75 --dedup_articles --run_root RUN \
        --dataset_name trqa_wiki2 --split test --subset_num 1000 --max_search_limit 10 --max_turn 15 \
        --temperature 0.7 --top_p 0.9 --data_path SHARD.jsonl --bm25_index_path IDX --model_path QWEN

This file only gives the step a number. It runs src/run_search_o1_prf.py UNCHANGED (same code that produced the
paper's numbers) and passes every command-line argument through.
"""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(REPO, "src", "run_search_o1_prf.py")
sys.path.insert(0, os.path.join(REPO, "src"))
# Search-o1's own helper modules (prompts.py, evaluate.py, bing_search.py, utils/, lcb_runner/).
# On the cluster: the existing Search-o1 clone. Elsewhere: ./setup_search_o1.sh puts them in third_party/.
SO1 = os.environ.get("SEARCH_O1_SCRIPTS", os.path.join(REPO, "third_party", "Search-o1", "scripts"))
if not os.path.exists(os.path.join(SO1, "prompts.py")):
    sys.exit(f"Search-o1 helper modules not found in {SO1}: set SEARCH_O1_SCRIPTS or run ./setup_search_o1.sh")
sys.path.append(SO1)
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
