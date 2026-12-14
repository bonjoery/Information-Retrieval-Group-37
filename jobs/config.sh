# Shared settings for all jobs. Sourced by jobs/NN_*.sh. Submit every job from the REPO ROOT:
#   cd /path/to/this/repo && mkdir -p logs && sbatch jobs/02_bm25_recall.sh
# Paths are the ones on the Radboud ICIS csedu cluster where the paper's runs were done.
BASE=/vol/csedu-nobackup/course/I00041_informationretrieval
ROOT=$BASE/users/jkampman                                   # group folder (index, venv, shards, data)

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}                            # this repository (results/ and logs/ go here)
INDEX=${INDEX:-$ROOT/wiki_index_bm25}                       # bm25s index from step 01 (5,910,177 passages)
TEST_Q=$ROOT/Search-o1/data/test_queries_wiki2.jsonl        # decrypted test queries (1258), see 00_prepare_queries.py
TEST_QRELS=$ROOT/Search-o1/data/test_qrels_wiki2.jsonl      # encrypted doc_ids: decrypted on the fly by src/eval_recall.py
VAL_QRELS=$ROOT/Search-o1/data/validation_qrels_wiki2.jsonl # plain text (1069 queries)
VAL_Q=$BASE/shared/trqa/data/wiki2/validation_queries_wiki2.jsonl
SHARDS=$ROOT/shards                                         # wiki2_test_shard00..08.jsonl (9 x ~140 test queries)
MODEL=$BASE/shared/Qwen2.5-7B-Instruct                      # full fp16 model, tensor-parallel over 2 RTX 2080 Ti
# Search-o1's own helper modules (prompts.py, evaluate.py, ...): the existing Search-o1 clone on the cluster
export SEARCH_O1_SCRIPTS=${SEARCH_O1_SCRIPTS:-$ROOT/Search-o1/scripts}
export HF_HUB_DISABLE_XET=1

source $ROOT/venvbm25/bin/activate                          # Python venv with bm25s 0.3.16, vLLM 0.6.4, ...
cd "$REPO"
mkdir -p results/test logs
for f in "$INDEX" "$TEST_Q" "$TEST_QRELS"; do [ -e "$f" ] || { echo "MISSING: $f"; exit 1; }; done

# Search-o1 array jobs: array task i (1-based) -> i-th shard file in sorted order
shard_file() { local files=($(ls $SHARDS/wiki2_test_shard*.jsonl | sort)); echo "${files[$(( $1 - 1 ))]}"; }
shard_name() { basename "$1" .jsonl | sed 's/wiki2_test_shard//'; }

# After a Search-o1 run: Windows-friendly copies of the outputs (':' -> '_') in RUN_DIR/download/,
# which 06_soft_match.py and 07_compare_runs.py read.
collect_outputs() {
  mkdir -p "$1/download"
  for f in "$1"/runs_prf/*/outputs/runs.baselines/*/*; do
    cp "$f" "$1/download/$(basename "$f" | tr ':' '_')"
  done
  python "$REPO/06_soft_match.py" "$1"/download/test.*.json
}
