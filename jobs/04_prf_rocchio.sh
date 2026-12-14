#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=2:30:00
#SBATCH --output=./logs/04_prf_rocchio-%j.out
# Step 04 (PRF recall table, rows "+ Rocchio" and "+ RM3-IDF, passage" on BM25d (1.2, 0.75)):
#   1. Rocchio grid on 300 validation queries (spread over all topics): d{5,10} t{10,20} w_q{0.5,0.8}
#   2. full test: plain BM25, best Rocchio, RM3-IDF d10 t20 w_q 0.8 (all k1=1.2, b=0.75)
#   3. paired t-tests vs plain BM25 (k1=1.2, b=0.75)
# (originally joery_rocchio.sh; needs results/test/k1.2_bm25.json from step 02 only for the t-tests)
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
[ -e "$VAL_Q" ] || { echo "MISSING validation queries $VAL_Q"; exit 1; }
OUT=results/rocchio_val; mkdir -p $OUT logs/prf
BASE_KB="--bm25_k1 1.2 --bm25_b 0.75"
VAL="python -u $REPO/02_eval_recall.py --index $INDEX --queries $VAL_Q --qrels $VAL_QRELS --sample 300 $BASE_KB"
TEST="python -u $REPO/02_eval_recall.py --index $INDEX --queries $TEST_Q --qrels $TEST_QRELS $BASE_KB"

echo "===== 1. Rocchio grid on validation $(date)"
$VAL --out $OUT/bm25.json 2>&1 | grep -E "rescored|^entity|^passage"
for D in 5 10; do for T in 10 20; do for W in 0.5 0.8; do echo "$D $T $W"; done; done; done |
xargs -P 4 -L 1 bash -c '$0 --prf_fb_docs $1 --prf_fb_terms $2 --prf_weight $3 --prf_term_select rocchio \
    --out '"$OUT"'/rocchio_d$1_t$2_w$3.json > logs/prf/rocchio_val_d$1_t$2_w$3.log 2>&1' "$VAL"
python $REPO/02_eval_recall.py summarize $OUT --metric entity@100
read D T W < <(python - <<'PY'
import json, glob
best = max((json.load(open(f)) for f in glob.glob("results/rocchio_val/rocchio_*.json")),
           key=lambda r: r["metrics"]["entity@100"])
c = best["config"]
print(c["prf_fb_docs"], c["prf_fb_terms"], c["prf_weight"])
PY
)
echo "best Rocchio on validation: d=$D t=$T weight=$W"

echo "===== 2. full test: BM25, Rocchio, RM3-IDF (all k1=1.2 b=0.75), in parallel $(date)"
$TEST --out results/test/k1.2_bm25.json > logs/prf/test_k1.2_bm25.log 2>&1 &
$TEST --prf_fb_docs $D --prf_fb_terms $T --prf_weight $W --prf_term_select rocchio \
    --out results/test/k1.2_rocchio_d${D}_t${T}_w${W}.json > logs/prf/test_k1.2_rocchio.log 2>&1 &
$TEST --prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.8 --prf_term_select rm3_idf \
    --out results/test/k1.2_rm3idf_d10_t20_w0.8.json > logs/prf/test_k1.2_rm3idf.log 2>&1 &
wait
for f in logs/prf/test_k1.2_bm25.log logs/prf/test_k1.2_rocchio.log logs/prf/test_k1.2_rm3idf.log; do
  grep -B1 -A6 "recall in %" $f; done

echo "===== 3. t-tests vs plain BM25 (k1=1.2 b=0.75) $(date)"
python $REPO/02_eval_recall.py compare results/test/k1.2_bm25.json results/test/k1.2_rocchio_d${D}_t${T}_w${W}.json
python $REPO/02_eval_recall.py compare results/test/k1.2_bm25.json results/test/k1.2_rm3idf_d10_t20_w0.8.json
echo "--- deduplicated recall (BM25d) + Holm"
python $REPO/03_prf_variants.py ttest results/test/k1.2_bm25.json \
    results/test/k1.2_rocchio_d${D}_t${T}_w${W}.json results/test/k1.2_rm3idf_d10_t20_w0.8.json
echo "===== done $(date)"
