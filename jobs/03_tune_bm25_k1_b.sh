#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=3:00:00
#SBATCH --output=./logs/03_tune_bm25_k1_b-%j.out
# Step 03 (Table "BM25d (k1, b)"): BM25 k1/b grid (k1 in {0.6,0.9,1.2,1.5}, b in {0.4,0.75,0.9}) on ALL
# 1069 validation queries, then the full test set for the settings in the paper:
#   (0.6, 0.4) best of the grid, (0.9, 0.4) Anserini default = SELECTED, (0.82, 0.68) / (4.46, 0.82)
#   Pyserini MS MARCO passage / document. No re-indexing: src/bm25_params.py rescores the index.
# Finally the t-tests behind the * in tab:BM25d (needs results/test/k1.2_bm25.json from step 02).
# Selection: entity_dedup R@3/R@10/R@100 on validation (0.9, 0.4 best R@3 and R@10, ties 0.6/0.4 on R@100).
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
[ -e "$VAL_Q" ] || { echo "MISSING validation queries $VAL_Q"; exit 1; }
mkdir -p results/kb_val
VAL="python -u $REPO/02_eval_recall.py --index $INDEX --queries $VAL_Q --qrels $VAL_QRELS"
TEST="python -u $REPO/02_eval_recall.py --index $INDEX --queries $TEST_Q --qrels $TEST_QRELS"

echo "===== k1/b grid on validation $(date)"
for K1 in 0.6 0.9 1.2 1.5; do for B in 0.4 0.75 0.9; do
  echo "--- k1=$K1 b=$B"
  $VAL --bm25_k1 $K1 --bm25_b $B --out results/kb_val/k${K1}_b${B}.json 2>&1 | grep -E "rescored|^entity|^passage|Error|error"
done; done
for M in entity_dedup@3 entity_dedup@10 entity_dedup@100 entity@100; do
  python $REPO/02_eval_recall.py summarize results/kb_val --metric $M
done

echo "===== test set $(date)"
for KB in "0.6 0.4" "0.9 0.4" "0.82 0.68" "4.46 0.82"; do
  set -- $KB
  $TEST --bm25_k1 $1 --bm25_b $2 --out results/test/bm25_k$1_b$2.json
done
echo "===== significance stars of tab:BM25d: each BM25d row vs BM25 (1.2, 0.75), paired t-test + Holm $(date)"
[ -e results/test/k1.2_bm25.json ] || $TEST --bm25_k1 1.2 --bm25_b 0.75 --out results/test/k1.2_bm25.json
python $REPO/08_ttest_bm25d_vs_bm25.py results/test/k1.2_bm25.json results/test/k1.2_bm25.json \
    results/test/bm25_k0.6_b0.4.json results/test/bm25_k0.82_b0.68.json \
    results/test/bm25_k0.9_b0.4.json results/test/bm25_k4.46_b0.82.json
echo "===== done $(date)"
