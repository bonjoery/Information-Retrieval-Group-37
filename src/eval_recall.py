"""
eval_recall.py: retrieval-only evaluation (no LLM) of our BM25 on TRQA, as in Table 4 of the paper.

For every query it retrieves the top-1000 passages and reports Recall@k (k = 3, 10, 100, 1000) in
three ways:
  passage       : relevant passages in top-k / all relevant passages
  entity        : relevant ENTITIES that have at least one passage in the top-k passages
                  / all relevant entities                          (our reading of the paper)
  entity_relpsg : relevant entities found through one of their RELEVANT passages in the top-k
                  / all relevant entities   (a judged-relevant passage is needed, not just any
                  passage of the article; likely closest to the paper)
  entity_dedup  : the ranking is first reduced to distinct entities (each entity at the rank of its
                  best passage), then recall over the top-k ENTITIES     (alternative reading)

Entity of a passage = its doc_id without the "-NNNN" passage number, e.g. "15641-0002" -> "15641"
(Wikipedia page id; the paper says each entity is one Wikipedia document split into passages).

Encrypted files (test qrels/queries with a "canary" field) are decrypted automatically.

Commands
  # baseline BM25
  python eval_recall.py --index IDX --queries Q.jsonl --qrels QRELS.jsonl --out results/test_bm25.json
  # with pseudo-relevance feedback
  python eval_recall.py ... --prf_fb_docs 10 --prf_fb_terms 20 --prf_weight 0.5 --prf_term_select rm3
  # table of all result files in a folder, best first (on entity R@100 by default)
  python eval_recall.py summarize results/tune_val [--metric entity@100]
  # paired t-test between two result files (same queries)
  python eval_recall.py compare results/test_bm25.json results/test_prf.json
"""
import argparse
import base64
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

KS = [3, 10, 100, 1000]


# ----------------------------------------------------------------------------- decryption
def decrypt(ciphertext_b64, password):
    """TRQA encryption: base64( plaintext XOR repeated sha256(canary) ). Verified on the test qrels:
    'O2+XUY2VXkGc2A==' with the canary -> '15641-0001'."""
    raw = base64.b64decode(ciphertext_b64)
    key = hashlib.sha256(password.encode()).digest()
    key = (key * (len(raw) // len(key) + 1))[: len(raw)]
    return bytes(a ^ b for a, b in zip(raw, key)).decode("utf-8")


def maybe_decrypt(value, canary):
    """Decrypt `value` if the row has a canary and the value decrypts to readable text; else keep it."""
    if not canary or not isinstance(value, str):
        return value
    try:
        out = decrypt(value, canary)
    except Exception:
        return value
    return out if out.isprintable() else value


def load_qrels(path):
    qrels = defaultdict(set)
    n_dec = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if int(r.get("relevance", 1)) <= 0:
                continue
            doc = maybe_decrypt(r["doc_id"], r.get("canary", ""))
            n_dec += doc != r["doc_id"]
            qrels[str(r["query_id"])].add(doc)
    print(f"qrels: {len(qrels)} queries, {sum(map(len, qrels.values()))} relevant passages "
          f"({n_dec} decrypted)", flush=True)
    return qrels


def load_queries(path):
    qs = {}
    n_dec = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            text = r.get("question") or r.get("query") or r.get("text")
            dec = maybe_decrypt(text, r.get("canary", ""))
            n_dec += dec != text
            qs[str(r.get("id", r.get("query_id")))] = dec
    print(f"queries: {len(qs)} ({n_dec} decrypted)", flush=True)
    return qs


def entity_of(doc_id):
    return doc_id.rsplit("-", 1)[0]


# ----------------------------------------------------------------------------- metrics
def recall_scores(ranked_ids, rel_docs):
    rel_ents = {entity_of(d) for d in rel_docs}
    ranked_ents = [entity_of(d) for d in ranked_ids]
    dedup = list(dict.fromkeys(ranked_ents))   # distinct entities, in order of their best passage
    out = {}
    for k in KS:
        out[f"passage@{k}"] = len(rel_docs & set(ranked_ids[:k])) / len(rel_docs)
        out[f"entity@{k}"] = len(rel_ents & set(ranked_ents[:k])) / len(rel_ents)
        out[f"entity_dedup@{k}"] = len(rel_ents & set(dedup[:k])) / len(rel_ents)
        # entity counts as found only via one of ITS RELEVANT passages (not any passage of the article)
        out[f"entity_relpsg@{k}"] = len({entity_of(d) for d in ranked_ids[:k] if d in rel_docs}) / len(rel_ents)
    return out


# ----------------------------------------------------------------------------- retrieval
def retrieve_all(queries, qids, args):
    """Returns {qid: [doc_id, ...]} with the top max(KS) passages per query."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bm25
    bm25.INDEX = args.index
    t0 = time.time()
    bm25.bm25impl("warm up", k=1)
    print(f"index loaded in {time.time() - t0:.0f}s ({bm25.retriever.scores['num_docs']:,} passages)", flush=True)
    if args.bm25_k1 is not None or args.bm25_b is not None:
        import bm25_params
        r = bm25.retriever
        bm25_params.set_k1_b(r, args.bm25_k1 if args.bm25_k1 is not None else float(r.k1),
                             args.bm25_b if args.bm25_b is not None else float(r.b))
    K = max(KS)
    runs = {}
    t0 = time.time()
    if args.prf_fb_docs > 0:
        import bm25_prf
        prf = bm25_prf.PRF(args.prf_fb_docs, args.prf_fb_terms, args.prf_weight, args.prf_term_select)
        print(f"PRF on: {prf.tag()}  e.g. {qids[0]} -> "
              f"{sorted(prf.expand(queries[qids[0]]).items(), key=lambda x: -x[1])[:12]}", flush=True)
        for i, qid in enumerate(qids):
            runs[qid] = [d["id"] for d in prf.search(queries[qid], k=K)]
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(qids)} queries, {time.time() - t0:.0f}s", flush=True)
    else:
        # Plain BM25: exactly what bm25.bm25impl does, but batched for speed.
        r = bm25.retriever
        k = min(K, r.scores["num_docs"])
        B = 10   # small batches so progress is printed often
        for s in range(0, len(qids), B):
            batch = qids[s:s + B]
            res, sc = r.retrieve(bm25.tokenize([queries[q] for q in batch]), k=k,
                                 show_progress=False, n_threads=args.threads)
            for qid, docs, scores in zip(batch, res, sc):
                runs[qid] = [d["id"] for d, x in zip(docs, scores) if x > 0]
            print(f"  {min(s + B, len(qids))}/{len(qids)} queries, {time.time() - t0:.0f}s", flush=True)
    print(f"retrieval done in {time.time() - t0:.0f}s", flush=True)
    return runs


def check_ids(runs, qrels):
    """Warn if corpus ids and qrels ids don't look alike (would silently give recall 0)."""
    pat = re.compile(r"^\d+-\d{4}$")
    retrieved = [d for ids in runs.values() for d in ids[:10]]
    rel = [d for s in qrels.values() for d in s]
    fr = sum(bool(pat.match(d)) for d in retrieved) / max(1, len(retrieved))
    fq = sum(bool(pat.match(d)) for d in rel) / max(1, len(rel))
    print(f"id check: {fr:.0%} of retrieved ids and {fq:.0%} of qrels ids look like '<pageid>-NNNN'; "
          f"examples retrieved {retrieved[:3]}, qrels {rel[:3]}", flush=True)
    if fr < 0.9 or fq < 0.9:
        print("WARNING: id formats differ; entity mapping / matching may be wrong!", flush=True)


# ----------------------------------------------------------------------------- reporting
def print_table(name, metrics, n):
    print(f"\n{name}  ({n} queries, recall in %)")
    print(f"{'':14s}" + "".join(f"{'R@' + str(k):>9s}" for k in KS))
    for kind in ("passage", "entity_relpsg", "entity", "entity_dedup"):
        print(f"{kind:14s}" + "".join(f"{metrics[f'{kind}@{k}']:9.2f}" for k in KS))
    print("paper Table 4 BM25 (partial Wiki2, entity): R@3 5.54  R@10 11.43  R@100 24.90  R@1000 43.82\n")


def evaluate(args):
    global KS
    KS = [k for k in KS if k <= args.max_k] or [args.max_k]
    qrels = load_qrels(args.qrels)
    queries = load_queries(args.queries)
    qids = [q for q in queries if q in qrels]
    missing = [q for q in queries if q not in qrels]
    if missing:
        print(f"note: {len(missing)} queries have no qrels and are skipped (e.g. {missing[:3]})")
    if args.sample:   # every n-th query: spread over all topics (the files are grouped by topic)
        qids = qids[:: max(1, len(qids) // args.sample)][: args.sample]
    if args.limit:
        qids = qids[: args.limit]
    if not qids:
        sys.exit("No query ids in common between queries and qrels: wrong files?")

    runs = retrieve_all(queries, qids, args)
    check_ids(runs, qrels)

    per_query = {q: recall_scores(runs[q], qrels[q]) for q in qids}
    metrics = {m: 100 * sum(pq[m] for pq in per_query.values()) / len(qids) for m in per_query[qids[0]]}
    config = {"index": args.index, "queries": args.queries, "qrels": args.qrels, "n_queries": len(qids),
              "prf_fb_docs": args.prf_fb_docs, "prf_fb_terms": args.prf_fb_terms,
              "prf_weight": args.prf_weight, "prf_term_select": args.prf_term_select,
              "bm25_k1": args.bm25_k1, "bm25_b": args.bm25_b}
    name = os.path.basename(args.out) if args.out else "result"
    print_table(name, metrics, len(qids))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"config": config, "metrics": metrics, "per_query": per_query}, f)
        print(f"saved {args.out}")
    if args.run_out:   # TREC run file: qid Q0 docid rank score tag (scores omitted -> 1/rank)
        with open(args.run_out, "w") as f:
            for q in qids:
                for rank, d in enumerate(runs[q], 1):
                    f.write(f"{q} Q0 {d} {rank} {1.0 / rank:.6f} {name}\n")
        print(f"saved {args.run_out}")


def summarize(folder, metric):
    rows = []
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".json"):
            with open(os.path.join(folder, fn)) as f:
                r = json.load(f)
            rows.append((fn, r["config"], r["metrics"]))
    rows.sort(key=lambda x: -x[2][metric])
    cols = [f"entity@{k}" for k in KS] + ["entity_relpsg@10", "passage@100"]
    print(f"sorted by {metric}\n{'file':45s}{'k1':>5s}{'b':>5s}{'docs':>5s}{'terms':>6s}{'w':>5s}{'select':>8s}"
          + "".join(f"{c:>17s}" for c in cols))
    for fn, c, m in rows:
        if c["prf_fb_docs"] > 0:
            setting = f"{c['prf_fb_docs']:5d}{c['prf_fb_terms']:6d}{c['prf_weight']:5.1f}{c['prf_term_select']:>8s}"
        else:
            setting = f"{'-':>5s}{'-':>6s}{'-':>5s}{'BM25':>8s}"
        k1, b = c.get("bm25_k1"), c.get("bm25_b")
        kb = f"{k1 if k1 is not None else 1.5:5.2f}{b if b is not None else 0.75:5.2f}"
        print(f"{fn[:44]:45s}{kb}{setting}" + "".join(f"{m.get(x, float('nan')):17.2f}" for x in cols))


def compare(a_path, b_path):
    """Paired two-sided t-test per metric (as in the paper, p < 0.05)."""
    with open(a_path) as f:
        a = json.load(f)
    with open(b_path) as f:
        b = json.load(f)
    qids = sorted(set(a["per_query"]) & set(b["per_query"]))
    print(f"{len(qids)} common queries; A = {a_path}, B = {b_path}")
    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None
    for m in a["metrics"]:
        if m.startswith("entity_dedup"):
            continue
        xa = [a["per_query"][q][m] for q in qids]
        xb = [b["per_query"][q][m] for q in qids]
        diffs = [y - x for x, y in zip(xa, xb)]
        mean = sum(diffs) / len(diffs)
        if ttest_rel:
            p = ttest_rel(xb, xa).pvalue
        else:   # normal approximation (fine for ~1000 queries)
            sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)) or 1e-12
            z = mean / (sd / math.sqrt(len(diffs)))
            p = math.erfc(abs(z) / math.sqrt(2))
        print(f"{m:14s} A {100 * sum(xa) / len(xa):6.2f}  B {100 * sum(xb) / len(xb):6.2f}  "
              f"diff {100 * mean:+6.2f}  p={p:.4f}{'  *' if p < 0.05 else ''}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        p = argparse.ArgumentParser()
        p.add_argument("cmd"); p.add_argument("folder"); p.add_argument("--metric", default="entity@100")
        a = p.parse_args()
        return summarize(a.folder, a.metric)
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        return compare(sys.argv[2], sys.argv[3])

    p = argparse.ArgumentParser(description="BM25 Recall@k on TRQA (no LLM).")
    p.add_argument("--index", required=True, help="bm25s index folder (python bm25.py build)")
    p.add_argument("--queries", required=True, help="queries jsonl (id, question); encrypted is ok")
    p.add_argument("--qrels", required=True, help="qrels jsonl (query_id, doc_id, ...); encrypted is ok")
    p.add_argument("--out", help="write metrics + per-query recall to this json")
    p.add_argument("--run_out", help="also write a TREC-style run file")
    p.add_argument("--limit", type=int, default=0, help="only the first N queries (quick test)")
    p.add_argument("--sample", type=int, default=0, help="use N queries spread evenly over the file")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max_k", type=int, default=1000, help="retrieve this many passages (100 = ~10x faster)")
    p.add_argument("--bm25_k1", type=float, default=None, help="rescore index with this k1 (index: 1.5)")
    p.add_argument("--bm25_b", type=float, default=None, help="rescore index with this b (index: 0.75)")
    p.add_argument("--prf_fb_docs", type=int, default=0, help="0 = no PRF (plain BM25)")
    p.add_argument("--prf_fb_terms", type=int, default=20)
    p.add_argument("--prf_weight", type=float, default=0.5, help="weight of the original query")
    p.add_argument("--prf_term_select", default="rm3", choices=["rm3", "rm3_idf", "rocchio"])
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
