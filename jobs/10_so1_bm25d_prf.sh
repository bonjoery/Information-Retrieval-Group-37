#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --mem=30G
#SBATCH --array=1-9%3
#SBATCH --output=./logs/10_so1_bm25d_prf-%A_%a.out
# Step 10 (end-to-end row "BM25d (1.2, 0.75) + Search-o1, + RM3-IDF, passage"): as step 09 with the
# selected budget (10, 15) plus passage-feedback PRF: RM3-IDF, d=10 feedback passages, t=20 terms, w_q=0.8.
#   sbatch jobs/10_so1_bm25d_prf.sh 10 15                 (originally joery_so1_bm25d_prf.sh)
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
MAXSEARCH=${1:-10}; MAXTURN=${2:-15}
FILE=$(shard_file $SLURM_ARRAY_TASK_ID); [ -n "$FILE" ] || { echo "no shard file for task $SLURM_ARRAY_TASK_ID"; exit 1; }
SHARD=$(shard_name "$FILE")
RUN_DIR=$REPO/results/search_o1_bm25d_prf/s${MAXSEARCH}_t${MAXTURN}/shard${SHARD}
mkdir -p "$RUN_DIR"; echo "shard $SHARD, max_search_limit $MAXSEARCH, max_turn $MAXTURN, BM25d + PRF -> $RUN_DIR"

python -u $REPO/04_run_search_o1.py \
    --bm25_k1 1.2 --bm25_b 0.75 --dedup_articles \
    --prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.8 --prf_term_select rm3_idf \
    --run_root "$RUN_DIR" \
    --dataset_name trqa_wiki2 \
    --split test \
    --subset_num 1000 \
    --max_search_limit $MAXSEARCH \
    --max_turn $MAXTURN \
    --temperature 0.7 \
    --top_p 0.9 \
    --data_path "$FILE" \
    --bm25_index_path $INDEX \
    --model_path "$MODEL"

collect_outputs "$RUN_DIR"
