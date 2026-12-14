"""
run_search_o1_divprf.py: copy of run_search_o1_prf.py plus --prf_feedback articles
(diversity-aware PRF: feedback = best passage of each of the top-d DISTINCT articles).

Original description: run Search-o1 (run_search_o1_attempt67.py) with BM25 + pseudo-relevance feedback,
WITHOUT editing run_search_o1_attempt67.py.

It takes four extra arguments, passes all other arguments unchanged to run_search_o1_attempt67.py,
and before starting:
  * replaces bm25.bm25impl by the PRF search (bm25_prf.PRF.search), so every search the LLM does uses PRF;
  * switches to its own working folder runs_prf/<setting>/ (e.g. runs_prf/prf_d10_t20_w0.5_rm3/).
    run_search_o1_attempt67.py writes ./cache and ./outputs relative to the working folder, so every
    PRF setting gets its OWN search cache and outputs and never reuses baseline BM25 results
    (the cache is keyed by query text only).

Extra arguments:
  --prf_fb_docs N        feedback passages (0 = PRF off = plain BM25, still in its own folder runs_prf/bm25/)
  --prf_fb_terms N       expansion words
  --prf_weight X         weight of the original query (0..1)
  --prf_term_select S    rm3 | rm3_idf | rocchio
  --run_root DIR         where runs_prf/ goes (default: the current folder)
  --bm25_k1 X --bm25_b Y rescore the index with these BM25 parameters (index was built with 1.5 / 0.75)
  --prf_feedback F       passages (default, as before) | articles (feedback from the top-d distinct articles)
  --dedup_articles       BM25_d: give Search-o1 at most ONE passage per article (the best-ranked one),
                         so its top_k results are top_k different articles

Example:
  python -u scripts/run_search_o1_prf.py --prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.5 \
      --dataset_name trqa_wiki2 --split test --subset_num 50 --data_path ... --bm25_index_path ... --model_path ...
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--prf_fb_docs", type=int, default=0)
pre.add_argument("--prf_fb_terms", type=int, default=20)
pre.add_argument("--prf_weight", type=float, default=0.5)
pre.add_argument("--prf_term_select", default="rm3", choices=["rm3", "rm3_idf", "rocchio"])
pre.add_argument("--run_root", default=os.getcwd())
pre.add_argument("--bm25_k1", type=float, default=None)
pre.add_argument("--bm25_b", type=float, default=None)
pre.add_argument("--dedup_articles", action="store_true")
pre.add_argument("--prf_feedback", default="passages", choices=["passages", "articles"])
prf_args, rest = pre.parse_known_args()
sys.argv = [os.path.join(HERE, "run_search_o1_attempt67.py")] + rest

import bm25                      # noqa: E402
import bm25_prf                  # noqa: E402  (captures the original bm25.bm25impl first)
import run_search_o1_attempt67 as search_o1   # noqa: E402

class ArticlePRF(bm25_prf.PRF):
    """PRF whose feedback set is the best passage of each of the top-d distinct articles (BM25d top-d)."""
    def search(self, query, k=10):
        n = 20 * self.fb_docs
        while True:
            base = bm25_prf.base_search(query, k=n)
            seen, fb = set(), []
            for d in base:
                a = d["id"].rsplit("-", 1)[0]
                if a not in seen:
                    seen.add(a)
                    fb.append(d)
                    if len(fb) == self.fb_docs:
                        break
            if len(fb) >= self.fb_docs or len(base) < n or n >= 200 * self.fb_docs:
                break
            n *= 4
        weighted = self.expand(query, feedback=fb)
        return self.score_weighted(weighted, k=k) if weighted else []


if prf_args.prf_fb_docs > 0:
    cls = ArticlePRF if prf_args.prf_feedback == "articles" else bm25_prf.PRF
    prf = cls(prf_args.prf_fb_docs, prf_args.prf_fb_terms, prf_args.prf_weight, prf_args.prf_term_select)
    inner = prf.search
    tag = prf.tag() + ("_artfb" if prf_args.prf_feedback == "articles" else "")
else:
    inner = bm25_prf.base_search
    tag = "bm25"

rescore = prf_args.bm25_k1 is not None or prf_args.bm25_b is not None
if rescore:
    tag += f"_k{prf_args.bm25_k1}_b{prf_args.bm25_b}"
if prf_args.dedup_articles:
    tag = tag.replace("bm25", "bm25d", 1) if tag.startswith("bm25") else tag + "_dedup"
_state = {"rescored": False}


def search(query, k=10):
    """What Search-o1 calls instead of bm25.bm25impl(query, k)."""
    if rescore and not _state["rescored"]:
        import bm25_params
        bm25_prf.base_search("warm up", k=1)          # make sure the index is loaded
        r = bm25.retriever
        bm25_params.set_k1_b(r, prf_args.bm25_k1 if prf_args.bm25_k1 is not None else float(r.k1),
                             prf_args.bm25_b if prf_args.bm25_b is not None else float(r.b))
        _state["rescored"] = True
    if not prf_args.dedup_articles:
        return inner(query, k=k)
    n = 5 * k
    while True:                                       # fetch more until we have k different articles
        docs = inner(query, k=n)
        seen, out = set(), []
        for d in docs:
            article = d["id"].rsplit("-", 1)[0]       # "15641-0002" -> article 15641
            if article not in seen:
                seen.add(article)
                out.append(d)
        if len(out) >= k or len(docs) < n or n >= 40 * k:
            return out[:k]
        n *= 4


bm25.bm25impl = search   # run_search_o1_attempt67 calls bm25.bm25impl(query, k=top_k)

run_dir = os.path.join(os.path.abspath(prf_args.run_root), "runs_prf", tag)
os.makedirs(run_dir, exist_ok=True)
os.chdir(run_dir)
print(f"[run_search_o1_prf] retrieval = {tag}; cache and outputs go to {run_dir}", flush=True)

search_o1.main()
