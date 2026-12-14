#!/bin/bash
#SBATCH --partition=csedu
#SBATCH --account=csedui00041
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --output=./logs/12_compare_end_to_end-%j.out
# Step 12 (tab:pipeline_baseline, tab:BM25d_pipeline, tab:budget): EM / SM10 / SM20 / SM50 / SM90 over all 9 shards (1258 questions)
# and exact McNemar tests (uncorrected p; Holm-Bonferroni was applied by hand per table).
# Needs the outputs of steps 08-11. CPU only, seconds. (No index or venv packages beyond the stdlib.)
cd "${SLURM_SUBMIT_DIR:-.}"
C="python $PWD/07_compare_runs.py"
R=results
echo "===== end-to-end table, budget (10, 15)"
$C table $R/search_o1_bm25_k1.2/s10_t15 $R/search_o1_bm25d/s10_t15 $R/search_o1_bm25d_prf/s10_t15 \
         $R/search_o1_k0.9_b0.4/plain/s10_t15 $R/search_o1_k0.9_b0.4/div/s10_t15
echo "===== search budgets, BM25d (1.2, 0.75)"
$C table $R/search_o1_bm25d/s5_t10 $R/search_o1_bm25d/s10_t15 $R/search_o1_bm25d/s15_t20
echo "===== McNemar"
$C mcnemar $R/search_o1_bm25_k1.2/s10_t15     $R/search_o1_bm25d/s10_t15            # dedup vs none
$C mcnemar $R/search_o1_bm25d/s10_t15         $R/search_o1_bm25d_prf/s10_t15        # passage PRF (1.2, 0.75)
$C mcnemar $R/search_o1_k0.9_b0.4/plain/s10_t15 $R/search_o1_k0.9_b0.4/div/s10_t15  # article PRF (0.9, 0.4)
$C mcnemar $R/search_o1_bm25d/s10_t15         $R/search_o1_k0.9_b0.4/plain/s10_t15  # (1.2, 0.75) vs (0.9, 0.4)
$C mcnemar $R/search_o1_bm25d/s10_t15         $R/search_o1_k0.9_b0.4/div/s10_t15
$C mcnemar $R/search_o1_bm25d_prf/s10_t15     $R/search_o1_k0.9_b0.4/div/s10_t15    # passage vs article PRF
for X in search_o1_bm25d_prf/s10_t15 search_o1_k0.9_b0.4/plain/s10_t15 search_o1_k0.9_b0.4/div/s10_t15; do
  $C mcnemar $R/search_o1_bm25_k1.2/s10_t15   $R/$X                                 # every tab:BM25d_pipeline row vs BM25 + Search-o1
done
$C mcnemar $R/search_o1_bm25d/s5_t10          $R/search_o1_bm25d/s10_t15            # budgets
$C mcnemar $R/search_o1_bm25d/s10_t15         $R/search_o1_bm25d/s15_t20
$C mcnemar $R/search_o1_bm25d/s5_t10          $R/search_o1_bm25d/s15_t20
