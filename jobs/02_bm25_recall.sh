#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=1:00:00
#SBATCH --output=./logs/02_bm25_recall-%j.out
# Step 02 (Phase 1, Table "BM25 recall" + first two rows of the BM25d table):
# plain BM25 on all 1258 test queries with the standard k1=1.2, b=0.75 (index rescored from 1.5/0.75).
# entity@k in the output = BM25 row, entity_dedup@k = BM25d (1.2, 0.75) row.
# Also the index default (k1=1.5) as an extra reference (results/test/bm25.json).
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
TEST="python -u $REPO/02_eval_recall.py --index $INDEX --queries $TEST_Q --qrels $TEST_QRELS"
$TEST --bm25_k1 1.2 --bm25_b 0.75 --out results/test/k1.2_bm25.json
$TEST --out results/test/bm25.json --run_out results/test/bm25.run
