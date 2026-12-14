#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=8:00:00
#SBATCH --output=./logs/01_build_index-%j.out
# Step 01: build the bm25s index of the partial TRQA Wikipedia corpus (run once, CPU only).
# The index used in the paper already exists at $ROOT/wiki_index_bm25 (built once with this code;
# bm25s 0.3.16, k1=1.5, b=0.75, lucene BM25). This job builds a NEW copy in ./index/wiki_index_bm25 and
# never overwrites the original. Resources here are an estimate (the original build was run interactively).
#   sbatch jobs/01_build_index.sh       then use it with:  INDEX=$PWD/index/wiki_index_bm25 sbatch jobs/...
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
mkdir -p index && cd index
python -u "$REPO/01_build_bm25_index.py" build      # reads the corpus path set in src/bm25.py (CORPUS)
