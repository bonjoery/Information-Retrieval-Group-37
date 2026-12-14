#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=1:30:00
#SBATCH --output=./logs/05_prf_rm3_tune-%j.out
# Step 05 (PRF setting d10 t20 w_q 0.8): RM3-IDF tuned EXACTLY like Rocchio in step 04: same 300
# validation queries (--sample 300), BM25 k1=1.2 b=0.75, grid d{5,10} t{10,20} w_q{0.5,0.8}.
# Result: no setting beats BM25d on R@100; d10 t20 w_q 0.8 is the best RM3-IDF setting on R@10 and the
# best Rocchio setting, so it is used for ALL PRF runs (retrieval and Search-o1).
# If the entity@100 winner is not d10 t20 w0.8 it is also run on the full test set + t-tests.
# (originally joery_rm3_retune.sh)
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
[ -e "$VAL_Q" ] || { echo "MISSING validation queries $VAL_Q"; exit 1; }
OUT=results/rm3_val; mkdir -p $OUT logs/prf
BASE_KB="--bm25_k1 1.2 --bm25_b 0.75"
VAL="python -u $REPO/02_eval_recall.py --index $INDEX --queries $VAL_Q --qrels $VAL_QRELS --sample 300 $BASE_KB"
TEST="python -u $REPO/02_eval_recall.py --index $INDEX --queries $TEST_Q --qrels $TEST_QRELS $BASE_KB"

echo "===== 1. RM3-IDF grid on validation (300 q, same subset as Rocchio) $(date)"
$VAL --out $OUT/bm25.json 2>&1 | grep -E "rescored|^entity|^passage"
for D in 5 10; do for T in 10 20; do for W in 0.5 0.8; do echo "$D $T $W"; done; done; done |
xargs -P 3 -L 1 bash -c '$0 --prf_fb_docs $1 --prf_fb_terms $2 --prf_weight $3 --prf_term_select rm3_idf \
    --out '"$OUT"'/rm3idf_d$1_t$2_w$3.json > logs/prf/rm3_val_d$1_t$2_w$3.log 2>&1' "$VAL"
echo "--- sorted by entity@100 (selection metric)"
python $REPO/02_eval_recall.py summarize $OUT --metric entity@100
echo "--- sorted by entity@10"
python $REPO/02_eval_recall.py summarize $OUT --metric entity@10
read D T W < <(python - <<'PY'
import json, glob
best = max((json.load(open(f)) for f in glob.glob("results/rm3_val/rm3idf_*.json")),
           key=lambda r: r["metrics"]["entity@100"])
c = best["config"]
print(c["prf_fb_docs"], c["prf_fb_terms"], c["prf_weight"])
PY
)
echo "best RM3-IDF on validation (entity@100): d=$D t=$T weight=$W"

NAME=k1.2_rm3idf_d${D}_t${T}_w${W}
if [ -e results/test/$NAME.json ]; then
  echo "===== 2. test result already exists: results/test/$NAME.json (not rerun)"
else
  echo "===== 2. full test for $NAME $(date)"
  $TEST --prf_fb_docs $D --prf_fb_terms $T --prf_weight $W --prf_term_select rm3_idf \
      --out results/test/$NAME.json > logs/prf/test_$NAME.log 2>&1
  grep -B1 -A6 "recall in %" logs/prf/test_$NAME.log
fi

echo "===== 3. t-tests vs plain BM25 k1=1.2 b=0.75 $(date)"
python $REPO/02_eval_recall.py compare results/test/k1.2_bm25.json results/test/$NAME.json
echo "--- with deduplicated recall + Holm"
python $REPO/03_prf_variants.py ttest results/test/k1.2_bm25.json results/test/$NAME.json
echo "===== done $(date)"
