#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --mem=30G
#SBATCH --array=1-27%3
#SBATCH --output=./logs/09_so1_bm25d_budgets-%A_%a.out
# Step 09 (end-to-end "BM25d (1.2, 0.75) + Search-o1" row and the search-budget appendix table):
# Search-o1 + Qwen2.5-7B with BM25d (k1=1.2, b=0.75, at most one passage per article), temperature 0.7,
# top_p 0.9. Only (max_search_limit, max_turn) varies: (5,10), (10,15) [selected], (15,20).
# Array task t: budget = (t-1) % 3, shard = (t-1) / 3   -> 27 tasks = 3 budgets x 9 shards.
#   sbatch jobs/09_so1_bm25d_budgets.sh                   (originally joery_so1_bm25d.sh)
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
LIMITS=("5 10" "10 15" "15 20")
read MAXSEARCH MAXTURN <<< "${LIMITS[$(( (SLURM_ARRAY_TASK_ID - 1) % 3 ))]}"
FILE=$(shard_file $(( (SLURM_ARRAY_TASK_ID - 1) / 3 + 1 ))); [ -n "$FILE" ] || { echo "no shard file for task $SLURM_ARRAY_TASK_ID"; exit 1; }
SHARD=$(shard_name "$FILE")
RUN_DIR=$REPO/results/search_o1_bm25d/s${MAXSEARCH}_t${MAXTURN}/shard${SHARD}
mkdir -p "$RUN_DIR"; echo "shard $SHARD, max_search_limit $MAXSEARCH, max_turn $MAXTURN -> $RUN_DIR"

python -u $REPO/04_run_search_o1.py \
    --bm25_k1 1.2 --bm25_b 0.75 --dedup_articles \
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
