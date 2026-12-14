#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=2:00:00
#SBATCH --output=./logs/06_prf_variants_val-%j.out
# Step 06 (selection of the article-feedback setting on 500 validation queries; originally joery_prf_plus.sh).
# PRF variants for TRQA (CPU only, expected ~30-40 min). Submit from the repo root: sbatch jobs/06_prf_variants_val.sh
#   1. validation (500 questions spread over all topics), two BM25 bases (1.2/0.75 = Search-o1 setting,
#      0.9/0.4 = tuned), 16 expansion settings x 4 final rankings each, 2 processes per base
#   2. full test (1258 q) for the 2 best expansion settings per base (+ best on R@1000) (chosen on validation)
#   3. paired t-tests vs plain BM25 of the SAME base, only for the run chosen on validation, + Holm
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
[ -e "$VAL_Q" ] || { echo "MISSING validation queries $VAL_Q: fix VAL_Q in jobs/common.sh"; exit 1; }

export OMP_NUM_THREADS=1
PP="python -u $REPO/03_prf_variants.py"
METRIC=entity_dedup@100
mkdir -p logs/prf

echo "===== 1. validation grid $(date)"
for KB in "1.2 0.75" "0.9 0.4"; do
  set -- $KB; D=results/prfplus_val/k$1_b$2; mkdir -p $D
  for S in 0 1; do
    $PP run --index $INDEX --queries $VAL_Q --qrels $VAL_QRELS --sample 500 --bm25_k1 $1 --bm25_b $2 \
        --grid full --shard $S --nshards 2 --out_dir $D > logs/prf/prfplus_val_k$1_b$2_s$S.log 2>&1 &
  done
done
wait
grep -h "saved\|Error\|error" logs/prf/prfplus_val_*.log
for KB in "1.2 0.75" "0.9 0.4"; do
  set -- $KB; D=results/prfplus_val/k$1_b$2
  $PP merge $D
  echo "--- validation, BM25 k1=$1 b=$2 (top 15 by $METRIC)"
  $PP table $D --metric $METRIC --top 15
  echo "--- same, top 8 by entity_dedup@1000"
  $PP table $D --metric entity_dedup@1000 --top 8
done

echo "===== 2. test: 2 best expansion settings per base (+ best on R@1000) $(date)"
for KB in "1.2 0.75" "0.9 0.4"; do
  set -- $KB; V=results/prfplus_val/k$1_b$2; D=results/prfplus_test/k$1_b$2; mkdir -p $D
  GRID=$($PP best $V --metric $METRIC --n 2)
  G1000=$($PP best $V --metric entity_dedup@1000 --n 1)
  [[ ",$GRID," == *",$G1000,"* ]] || GRID="$GRID,$G1000"
  echo "k1=$1 b=$2: test grid $GRID"
  for S in 0 1; do
    $PP run --index $INDEX --queries $TEST_Q --qrels $TEST_QRELS --bm25_k1 $1 --bm25_b $2 \
        --grid "$GRID" --shard $S --nshards 2 --out_dir $D > logs/prf/prfplus_test_k$1_b$2_s$S.log 2>&1 &
  done
done
wait
grep -h "saved\|Error\|error" logs/prf/prfplus_test_*.log

echo "===== 3. test results + t-tests $(date)"
for KB in "1.2 0.75" "0.9 0.4"; do
  set -- $KB; V=results/prfplus_val/k$1_b$2; D=results/prfplus_test/k$1_b$2
  $PP merge $D
  echo "--- test, BM25 k1=$1 b=$2 (all test runs; only the val-chosen ones count for the paper)"
  $PP table $D --metric $METRIC --top 20
  B100=$($PP bestvariant $V entity_dedup@100)
  B1000=$($PP bestvariant $V entity_dedup@1000)
  echo "chosen on validation: by dedup@100 = $B100, by dedup@1000 = $B1000"
  RUNS="$D/$B100.json"
  [ "$B1000" != "$B100" ] && [ -e "$D/$B1000.json" ] && RUNS="$RUNS $D/$B1000.json"
  $PP ttest $D/bm25.json $RUNS
done
echo "===== done $(date)"
