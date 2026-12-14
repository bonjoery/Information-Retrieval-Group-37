# Pseudo-relevance feedback for BM25 + Search-o1 on TRQA-Wiki2

Code for the Information Retrieval course project of group 37 (Joery Clements, Jochem Kampman,
Renske Zeppenfeldt), Radboud University, 2026. We reproduce the BM25 retrieval and the Search-o1
end-to-end results of the Total Recall QA (TRQA) paper on the partial Wiki2 corpus, then add
article-level deduplication (BM25d), tune BM25's k1/b, and test pseudo-relevance feedback (PRF:
RM3-IDF with passage or article feedback, and Rocchio).

All experiments ran on the Radboud ICIS **csedu** SLURM cluster (RTX 2080 Ti, 11 GB). The job
scripts in `jobs/` still use the cluster paths, so they can be resubmitted there as they are.
Data, the index, model weights and run outputs are **not** in this repository.

## Layout

```
00_prepare_queries.py           helper: decrypt TRQA test queries + split into shards (see "Data")
01_build_bm25_index.py          build the bm25s index of the partial Wikipedia corpus
02_eval_recall.py               retrieval-only R@k: BM25, BM25d, k1/b rescoring, RM3 / RM3-IDF / Rocchio PRF, t-tests
03_prf_variants.py              passage vs article feedback, fusion variants, t-tests + Holm
04_run_search_o1.py             Search-o1 + Qwen2.5-7B with BM25 / BM25d / passage-feedback PRF
05_run_search_o1_article_prf.py Search-o1 with article-feedback PRF
06_soft_match.py                EM and Soft Match SM10/20/50/90 of Search-o1 outputs
07_compare_runs.py              end-to-end tables over all shards + exact McNemar tests
08_ttest_bm25d_vs_bm25.py       t-tests (+ Holm) behind the * in the BM25d table
src/                            the code itself (see "Provenance")
jobs/                           SLURM jobs, numbered in the order they must run; jobs/config.sh = all paths
setup_search_o1.sh              fetch upstream Search-o1 (only needed off the cluster)
results/  logs/                 created by the jobs (git-ignored)
```

Each numbered `.py` file is a thin entry point that runs the matching file in `src/` unchanged
and passes all arguments through; its docstring shows typical commands.

## Steps, jobs and the paper

Run on the cluster from the repository root, one after the other (`mkdir -p logs` first).
Retrieval jobs are CPU only (about 20 min to 2.5 h); Search-o1 jobs use 2 GPUs, one array task per
test shard (about 140 questions, under 1.5 h each).

| Step | Job | What | Paper (label in `sigconf.tex`) | Output |
|---|---|---|---|---|
| 01 | `01_build_index.sh` | bm25s index, 5,910,177 passages | Method, Benchmark | `index/wiki_index_bm25` |
| 02 | `02_bm25_recall.sh` | BM25 (1.2, 0.75) on 1258 test queries | `tab:BM25d` rows BM25 (1.2, 0.75) (`entity@k`) and BM25d (1.2, 0.75) (`entity_dedup@k`); also the BM25d (1.2, 0.75) row of `tab:PRF_recall` | `results/test/k1.2_bm25.json` |
| 03 | `03_tune_bm25_k1_b.sh` | k1/b grid on all 1069 validation queries, then 4 settings on test | `tab:BM25d` rows (0.6, 0.4), (0.82, 0.68), (0.9, 0.4), (4.46, 0.82), the * via `08_ttest_bm25d_vs_bm25.py`; validation choice of (0.9, 0.4) in Experimental setup; (0.9, 0.4) row of `tab:PRF_recall` | `results/kb_val/`, `results/test/bm25_k*_b*.json` |
| 04 | `04_prf_rocchio.sh` | Rocchio grid (300 val), test: Rocchio + RM3-IDF passage at (1.2, 0.75), t-tests | `tab:PRF_recall` rows "+ Rocchio", "+ RM3-IDF, passage" on (1.2, 0.75) | `results/test/k1.2_rocchio_*.json`, `k1.2_rm3idf_d10_t20_w0.8.json` |
| 05 | `05_prf_rm3_tune.sh` | RM3-IDF grid on the same 300 val queries | Experimental setup (choice of d, t, w_q) | `results/rm3_val/` |
| 06 | `06_prf_variants_val.sh` | passage/article feedback on 500 val queries, both bases | Experimental setup (article feedback on (0.9, 0.4)) | `results/prfplus_val/`, `results/prfplus_test/` |
| 07 | `07_prf_feedback_type.sh` | passage vs article feedback on test, both bases, t-tests + Holm | `tab:PRF_recall` rows "+ RM3-IDF, article" (1.2, 0.75) and both PRF rows on (0.9, 0.4) | `results/prfplus_fb/k*_b*/` |
| 08 | `08_so1_bm25.sh` | Search-o1, BM25 (1.2, 0.75), no dedup | `tab:pipeline_baseline` row "BM25 + Search-o1" | `results/search_o1_bm25_k1.2/s10_t15/` |
| 09 | `09_so1_bm25d_budgets.sh` | Search-o1, BM25d (1.2, 0.75), budgets (5,10) (10,15) (15,20) | `tab:BM25d_pipeline` row "BM25d (1.2, 0.75)"; appendix `tab:budget` | `results/search_o1_bm25d/s*_t*/` |
| 10 | `10_so1_bm25d_prf.sh 10 15` | Search-o1, BM25d (1.2, 0.75) + RM3-IDF passage feedback | `tab:BM25d_pipeline` row "+ RM3-IDF, passage" | `results/search_o1_bm25d_prf/s10_t15/` |
| 11 | `11_so1_tuned_article_prf.sh plain` / `div` | Search-o1, BM25d (0.9, 0.4) without / with article-feedback PRF | `tab:BM25d_pipeline` rows "BM25d (0.9, 0.4)" and "+ RM3-IDF, article" | `results/search_o1_k0.9_b0.4/{plain,div}/s10_t15/` |
| 12 | `12_compare_end_to_end.sh` | EM/SM tables over 9 shards + McNemar for every pair the paper discusses | `tab:pipeline_baseline`, `tab:BM25d_pipeline`, `tab:budget` and their significance claims | log only |

Submit commands: `sbatch jobs/NN_*.sh`, except `sbatch jobs/10_so1_bm25d_prf.sh 10 15`,
`sbatch -J plain jobs/11_so1_tuned_article_prf.sh plain` and `sbatch -J div jobs/11_so1_tuned_article_prf.sh div`.
Step 07 prints validation numbers from step 06, and steps 04/05 use `results/test/k1.2_bm25.json`
from step 02 for their t-tests; everything else is independent within a stage.

Reading the result files: every recall JSON has `metrics` with `entity@k` (all passages, the
"BM25" rows), `entity_dedup@k` (ranking reduced to one passage per article, the "BM25d" rows),
`passage@k` and `entity_relpsg@k`, plus per-query scores used by the t-tests. In `03_prf_variants.py`
output, `psg_rm3idf_d10_t20_w0.8_prf` is passage feedback and `ent_rm3idf_d10_t20_w0.8_prf` is
article feedback.

## Exact settings

| | Setting |
|---|---|
| Corpus | TRQA partial Wikipedia corpus `corpus_wikipedia_en-20251001_rewritten_partial.jsonl`, 5.9M passages; entity = Wikipedia page id (doc_id `"15641-0002"` is entity `15641`) |
| Index | `bm25s` 0.3.16, lucene BM25 and IDF, built with k1 = 1.5, b = 0.75; text = title + passage; lowercase, English stopwords, Snowball (PyStemmer) English stemmer |
| BM25 parameters | rescored without re-indexing by `src/bm25_params.py`: **(1.2, 0.75)** standard / TRQA, **(0.9, 0.4)** Anserini default, selected on validation; also (0.6, 0.4), (0.82, 0.68), (4.46, 0.82) |
| BM25d | after ranking, keep only the best passage of each article (`--dedup_articles`; `entity_dedup@k` in recall) |
| PRF | RM3-IDF (`rm3_idf`): term weight = IDF(w) x sum over feedback docs of f(w,D)/abs(D) x normalised score(D); **d = 10 feedback docs, t = 20 terms, w_q = 0.8**; Q' = w_q Q + (1 - w_q) E, every passage rescored with BM25 using these term weights |
| Feedback set | **passage feedback** = top-10 passages; **article feedback** = best passage of each of the top-10 distinct articles (top-10 of BM25d) |
| Rocchio | gamma = 0, TF-IDF vectors L2-normalised, centroid of the feedback docs, same d/t/w_q grid; best d10 t20 w_q 0.8 |
| PRF tuning | d in {5, 10}, t in {10, 20}, w_q in {0.5, 0.8} on 300 validation queries (every n-th query, spread over all topics) at (1.2, 0.75); article feedback checked on 500 validation queries at (0.9, 0.4) |
| LLM | Qwen2.5-7B-Instruct, fp16, vLLM 0.6.4, tensor parallel over 2 GPUs, max_model_len 8192, enforce_eager |
| Search-o1 | **max_search_limit 10, max_turn 15** (selected from (5,10), (10,15), (15,20)); 10 passages per search, at most 3000 characters each |
| Sampling (reasoning) | **temperature 0.7, top_p 0.9, top_k 20**, repetition penalty 1.0 |
| Sampling (Reason-in-Documents) | fixed in the code: temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.05 |
| Evaluation | entity Recall@3/10/100/1000 (paired two-sided t-tests); EM and Soft Match SM10/20/50/90 (prediction within X% of the gold number), exact McNemar; Holm-Bonferroni within each table, alpha = 0.05 (applied in the scripts for recall; for the McNemar p-values of the end-to-end tables by hand) |
| Data | TRQA-Wiki2: 1258 test queries (9 shards of about 140), 1069 validation queries |

vLLM sampling is not seeded, so end-to-end numbers can differ slightly between reruns. The
retrieval numbers are deterministic.

## Data and TRQA decryption

Paths are set in `jobs/config.sh`:

* corpus: `shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl` (path in `src/bm25.py`)
* test queries (decrypted copy) and test/validation qrels: `users/jkampman/Search-o1/data/`
* validation queries: `shared/trqa/data/wiki2/validation_queries_wiki2.jsonl`
* test shards for Search-o1: `users/jkampman/shards/wiki2_test_shard00.jsonl ... 08.jsonl`
* model: `shared/Qwen2.5-7B-Instruct`; index: `users/jkampman/wiki_index_bm25`

The TRQA test files are encrypted so that they don't end up in web crawls. Each encrypted row has a
public `canary` field, and the plaintext is `base64decode(value) XOR sha256(canary)` (the hash repeated
to the length of the value). `decrypt()` in `src/eval_recall.py` implements this. Recall evaluation
decrypts queries and qrel doc_ids on the fly, so no key or password is needed. Search-o1 reads plain
questions, so it uses a decrypted copy. `00_prepare_queries.py` rebuilds that copy and the shards from
the encrypted download. It is not the script that made the cluster copies, so compare its output with
them before relying on it.

## Environment

On the cluster every job activates `users/jkampman/venvbm25` (Python with bm25s 0.3.16, PyStemmer,
scipy, vLLM 0.6.4, torch, transformers). `requirements.txt` lists the same packages. Search-o1's own
modules (`prompts.py`, `evaluate.py`, `bing_search.py`, `utils/`, `lcb_runner/`) come from the
Search-o1 clone on the cluster (`SEARCH_O1_SCRIPTS` in `jobs/config.sh`). Elsewhere, run
`./setup_search_o1.sh` and `export SEARCH_O1_SCRIPTS=$PWD/third_party/Search-o1/scripts`.

## Provenance

`src/` holds the exact files that produced the paper's numbers, byte for byte (`src/CHECKSUMS.md5`;
check against the cluster with `cd users/jkampman/Search-o1/scripts && md5sum -c <repo>/src/CHECKSUMS.md5`):

| `src/` file | role |
|---|---|
| `bm25.py` | index build and plain BM25 search (bm25s) |
| `bm25_params.py` | change k1/b of an existing bm25s index exactly (recovers tf and length from stored scores) |
| `bm25_prf.py` | RM3 / RM3-IDF / Rocchio query expansion and weighted BM25 rescoring |
| `eval_recall.py` | recall evaluation, TRQA decryption, summaries, t-tests |
| `prf_plus.py` | passage vs article feedback and fusion variants, Holm-corrected t-tests |
| `run_search_o1_attempt67.py` | Search-o1 (from upstream `run_search_o1.py`) with Bing replaced by our BM25 and a TRQA loader |
| `run_search_o1_prf.py` | wraps it with k1/b rescoring, BM25d and PRF, one cache/output folder per setting |
| `run_search_o1_divprf.py` | same, plus article feedback |
| `soft_match.py`, `compare_runs.py` | EM / SM scoring and McNemar tests |

The numbered jobs are the original job scripts. Only paths changed: scripts are called through the
numbered entry points, and results and logs go to this repository. Original names: 04 = `joery_rocchio.sh`,
05 = `joery_rm3_retune.sh`, 06 = `joery_prf_plus.sh`, 07 = `joery_prf_fb.sh`, 08 = `joery_so1_bm25_k12.sh`,
09 = `joery_so1_bm25d.sh` (all 9 shards in one array), 10 = `joery_so1_bm25d_prf.sh`, 11 = `joery_so1_div.sh`.
Steps 02 and 03 collect commands from `joery_pipeline.sh` / `joery_sweeps.sh` and the hand-run test
evaluations. Step 01, step 12 and `08_ttest_bm25d_vs_bm25.py` are new wrappers around tests and commands that were run interactively; the t-test script reproduces the * of `tab:BM25d` exactly from the saved result files.
`07_compare_runs.py table` also prints a suggested `joery_so1_bm25d_prf.sh` command. That is a
leftover from the original workflow (the job is now `jobs/10_so1_bm25d_prf.sh`).

Search-o1 is by Li et al. (MIT licence, https://github.com/sunnynexus/Search-o1); TRQA is the
Total Recall QA benchmark.
