#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --qos=csedu-normal
#SBATCH --account=csedui00041
#SBATCH --gres=gpu:2
#SBATCH --time=01:30:00
#SBATCH --mem=30G
#SBATCH --array=1-9%2
#SBATCH --output=./logs/11_so1_tuned-%x-%A_%a.out
# Step 11 (end-to-end rows "BM25d (0.9, 0.4) + Search-o1" and "+ RM3-IDF, article"): Search-o1 on the
# TUNED BM25d base (k1=0.9, b=0.4), budget (10, 15), temperature 0.7, top_p 0.9. Two runs:
#   plain : BM25d (0.9, 0.4)
#   div   : BM25d (0.9, 0.4) + article-feedback PRF (top-10 distinct articles), RM3-IDF, t=20, w_q=0.8
#   sbatch -J plain jobs/11_so1_tuned_article_prf.sh plain
#   sbatch -J div   jobs/11_so1_tuned_article_prf.sh div      (originally joery_so1_div.sh)
source "${SLURM_SUBMIT_DIR:-.}/jobs/config.sh"
MODE=${1:?usage: sbatch -J plain jobs/11_so1_tuned_article_prf.sh plain|div}
case $MODE in
  plain) PRF_ARGS="--prf_fb_docs 0" ;;
  div)   PRF_ARGS="--prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.8 --prf_term_select rm3_idf --prf_feedback articles" ;;
  *) echo "MODE must be plain or div"; exit 1 ;;
esac
MAXSEARCH=10; MAXTURN=15
FILE=$(shard_file $SLURM_ARRAY_TASK_ID); [ -n "$FILE" ] || { echo "no shard file for task $SLURM_ARRAY_TASK_ID"; exit 1; }
SHARD=$(shard_name "$FILE")
RUN_DIR=$REPO/results/search_o1_k0.9_b0.4/$MODE/s${MAXSEARCH}_t${MAXTURN}/shard${SHARD}
mkdir -p "$RUN_DIR"; echo "task $SLURM_ARRAY_TASK_ID -> $FILE, mode $MODE -> $RUN_DIR"

python -u $REPO/05_run_search_o1_article_prf.py \
    --bm25_k1 0.9 --bm25_b 0.4 --dedup_articles $PRF_ARGS \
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
