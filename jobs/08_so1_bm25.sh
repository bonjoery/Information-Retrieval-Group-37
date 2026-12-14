#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --mem=30G
#SBATCH --array=1-9%2
#SBATCH --output=./logs/08_so1_bm25-%A_%a.out
# Step 08 (Phase 1, end-to-end row "BM25 (1.2, 0.75) + Search-o1"): Search-o1 + Qwen2.5-7B-Instruct with
# plain BM25 (no deduplication) at k1=1.2, b=0.75, budget (max_search_limit 10, max_turn 15),
# temperature 0.7, top_p 0.9, top_k (sampling) 20, 10 passages per search. One array task per test shard.
#   sbatch jobs/08_so1_bm25.sh                            (originally joery_so1_bm25_k12.sh)
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
FILE=$(shard_file $SLURM_ARRAY_TASK_ID); [ -n "$FILE" ] || { echo "no shard file for task $SLURM_ARRAY_TASK_ID"; exit 1; }
SHARD=$(shard_name "$FILE"); MAXSEARCH=10; MAXTURN=15
RUN_DIR=$REPO/results/search_o1_bm25_k1.2/s${MAXSEARCH}_t${MAXTURN}/shard${SHARD}
mkdir -p "$RUN_DIR"; echo "task $SLURM_ARRAY_TASK_ID -> $FILE -> $RUN_DIR"

python -u $REPO/04_run_search_o1.py \
    --bm25_k1 1.2 --bm25_b 0.75 --prf_fb_docs 0 \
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
