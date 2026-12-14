#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=4
#SBATCH --mem=31G
#SBATCH --time=1:00:00
#SBATCH --output=./logs/07_prf_feedback_type-%j.out
# Step 07 (PRF recall table: "+ RM3-IDF, passage" and "+ RM3-IDF, article" rows on BOTH bases;
# originally joery_prf_fb.sh).
# Passage feedback vs article feedback, RM3-IDF d10 t20 w_q 0.8, on BOTH bases, full test set
# (CPU only, ~20-25 min). Submit from the repo root:   sbatch jobs/07_prf_feedback_type.sh
# Also prints the matching validation numbers from the
# earlier prf_plus job (results/prfplus_val).
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
export OMP_NUM_THREADS=1
PP="python -u $REPO/03_prf_variants.py"
GRID="psg:rm3idf:10:20:0.8,ent:rm3idf:10:20:0.8"
mkdir -p logs/prf

echo "===== validation (500 q, from the earlier prf_plus job), PRF only, dedup recall"
python - <<'PY'
import json, os
for kb in ("k1.2_b0.75", "k0.9_b0.4"):
    for v in ("bm25", "psg_rm3idf_d10_t20_w0.8_prf", "ent_rm3idf_d10_t20_w0.8_prf"):
        p = f"results/prfplus_val/{kb}/{v}.json"
        if os.path.exists(p):
            m = json.load(open(p))["metrics"]
            print(f"{kb:12s}{v:32s}" + "".join(f"{m[f'entity_dedup@{k}']:8.2f}" for k in (3, 10, 100, 1000)))
        else:
            print(f"{kb:12s}{v:32s} missing ({p})")
PY

for KB in "1.2 0.75" "0.9 0.4"; do
  set -- $KB; D=results/prfplus_fb/k$1_b$2; mkdir -p $D
  echo "===== test, BM25 k1=$1 b=$2 $(date)"
  for S in 0 1; do
    $PP run --index $INDEX --queries $TEST_Q --qrels $TEST_QRELS --bm25_k1 $1 --bm25_b $2 \
        --grid "$GRID" --shard $S --nshards 2 --out_dir $D > logs/prf/prffb_k$1_b$2_s$S.log 2>&1 &
  done
  wait
  grep -h "saved\|Error" logs/prf/prffb_k$1_b$2_s*.log
  $PP merge $D
  $PP table $D --metric entity_dedup@100 --top 20
  echo "--- each feedback type vs BM25d (same base)"
  $PP ttest $D/bm25.json $D/psg_rm3idf_d10_t20_w0.8_prf.json $D/ent_rm3idf_d10_t20_w0.8_prf.json
  echo "--- article vs passage feedback directly (A = passage)"
  $PP ttest $D/psg_rm3idf_d10_t20_w0.8_prf.json $D/ent_rm3idf_d10_t20_w0.8_prf.json
done
echo "===== done $(date)"
