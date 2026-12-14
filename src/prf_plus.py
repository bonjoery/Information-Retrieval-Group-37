"""
prf_plus.py: PRF variants aimed at TRQA (many relevant entities per question), retrieval only.

Why plain RM3/Rocchio fail here (see results/test/k1.2_*.json):
  * BM25's top-10 contains no relevant entity for ~2/3 of the questions, so feedback is mostly noise;
  * the top passages often come from 1-3 articles, so the expansion words are the NAMES of those
    articles (e.g. "brezhnev, leonid" for "... Secretaries who served BEFORE Leonid Brezhnev"):
    the query drifts towards one entity, while TRQA needs many different entities.

Variants tried here (all on one BM25 base, k1/b set with --bm25_k1/--bm25_b):
  feedback set   psg : top-d passages (as before)
                 ent : top-d DISTINCT ARTICLES (best passage of each), i.e. feedback from BM25d
  term choice    rm3idf : P(w|R) * idf(w)                          (as before)
                 cons   : "consensus" words: number of feedback passages that contain w * idf(w),
                          only words in >= 2 feedback passages -> favours words SHARED by the
                          retrieved entities (their category) over the name of one entity
  final ranking  prf    : the expanded-query ranking
                 rrf    : reciprocal-rank fusion of BM25 and PRF (k=60)
                 comb   : CombSUM of min-max normalised BM25 and PRF scores (0.5 / 0.5)
                 keep100: BM25's top-100 unchanged, ranks 101-1000 filled from the PRF ranking

Every question is retrieved once with BM25 (top 1000) and once per expansion setting; the fused
rankings cost nothing extra. Questions can be split over several processes (--shard i --nshards n).

Commands
  python prf_plus.py run   --index IDX --queries Q --qrels R --out_dir D [--sample 500] \
                           [--bm25_k1 0.9 --bm25_b 0.4] [--grid full|SPEC] [--shard 0 --nshards 3]
  python prf_plus.py merge D                    # shards -> D/<variant>.json (eval_recall format)
  python prf_plus.py table D [--metric entity_dedup@100]
  python prf_plus.py best D [--metric entity_dedup@100] [--n 3]   # prints the best expansion specs
  python prf_plus.py bestvariant D [entity_dedup@100]       # name of the single best run
  python prf_plus.py ttest D/bm25.json D/<variant>.json [...]      # paired t-tests + Holm

SPEC = comma-separated expansion settings "fb:sel:d:t:w", e.g. "ent:cons:10:20:0.8,psg:rm3idf:10:20:0.8"
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

KS = [3, 10, 100, 1000]
K = 1000
MODES = ["prf", "rrf", "comb", "keep100"]


def full_grid():
    return [f"{fb}:{sel}:{d}:20:{w}" for fb in ("psg", "ent") for sel in ("rm3idf", "cons")
            for d in (10, 20) for w in (0.5, 0.8)]


def parse_spec(s):
    fb, sel, d, t, w = s.split(":")
    assert fb in ("psg", "ent") and sel in ("rm3idf", "cons")
    return fb, sel, int(d), int(t), float(w)


def spec_name(s):
    fb, sel, d, t, w = parse_spec(s)
    return f"{fb}_{sel}_d{d}_t{t}_w{w}"


# ----------------------------------------------------------------------------- retrieval pieces
class Engine:
    def __init__(self, index, k1, b):
        import bm25
        import bm25_prf
        bm25.INDEX = index
        t0 = time.time()
        bm25.bm25impl("warm up", k=1)
        print(f"index loaded in {time.time() - t0:.0f}s", flush=True)
        if k1 is not None or b is not None:
            import bm25_params
            r = bm25.retriever
            bm25_params.set_k1_b(r, k1 if k1 is not None else float(r.k1), b if b is not None else float(r.b))
        self.r = bm25.retriever
        self.vocab = self.r.vocab_dict
        self.helper = bm25_prf.PRF()          # only for score_weighted / _idf / _words
        self.words = bm25_prf._words
        self._tok_cache = {}

    def idf(self, w):
        return self.helper._idf(self.r, self.vocab[w])

    def doc_words(self, d):
        key = d["id"]
        if key not in self._tok_cache:
            self._tok_cache[key] = [w for w in self.words(d["title"] + " " + d["text"]) if w in self.vocab and w]
        return self._tok_cache[key]

    def query_model(self, q):
        qw = [w for w in self.words(q) if w in self.vocab and w]
        return {w: c / len(qw) for w, c in Counter(qw).items()} if qw else {}

    def search(self, weighted, k=K):
        return self.helper.score_weighted(weighted, k=k) if weighted else []

    # ---------------------------------------------------------------- expansion
    def feedback(self, base, fb, d):
        if fb == "psg":
            return base[:d]
        seen, out = set(), []
        for doc in base:                       # best passage per article, in rank order
            e = doc["id"].rsplit("-", 1)[0]
            if e not in seen:
                seen.add(e)
                out.append(doc)
                if len(out) == d:
                    break
        return out

    def expand(self, q_model, feedback, sel, t, w):
        if not feedback or not q_model:
            return q_model
        if sel == "rm3idf":
            total = sum(x["score"] for x in feedback) or 1.0
            score = Counter()
            for doc in feedback:
                words = self.doc_words(doc)
                if not words:
                    continue
                p_doc = doc["score"] / total
                for word, tf in Counter(words).items():
                    score[word] += p_doc * tf / len(words)
            ranked = sorted(score, key=lambda x: score[x] * self.idf(x), reverse=True)[:t]
            weights = {x: score[x] for x in ranked}
        else:   # consensus
            df = Counter()
            for doc in feedback:
                df.update(set(self.doc_words(doc)))
            cand = {x: c * self.idf(x) for x, c in df.items() if c >= 2}
            ranked = sorted(cand, key=cand.get, reverse=True)[:t]
            weights = {x: cand[x] for x in ranked}
        z = sum(weights.values())
        if z <= 0:
            return q_model
        final = Counter()
        for x, p in q_model.items():
            final[x] += w * p
        for x, p in weights.items():
            final[x] += (1 - w) * p / z
        return dict(final)


# ----------------------------------------------------------------------------- fusion
def ids(run):
    return [d["id"] for d in run]


def rrf(a, b, k=60):
    s = Counter()
    for run in (a, b):
        for i, d in enumerate(run):
            s[d["id"]] += 1.0 / (k + i + 1)
    return [x for x, _ in s.most_common(K)]


def comb(a, b, alpha=0.5):
    def norm(run):
        if not run:
            return {}
        hi, lo = run[0]["score"], run[-1]["score"]
        rng = (hi - lo) or 1.0
        return {d["id"]: (d["score"] - lo) / rng for d in run}
    na, nb = norm(a), norm(b)
    s = {x: alpha * na.get(x, 0.0) + (1 - alpha) * nb.get(x, 0.0) for x in set(na) | set(nb)}
    return sorted(s, key=lambda x: -s[x])[:K]


def keep(a, b, m=100):
    head = ids(a)[:m]
    seen = set(head)
    tail = [x for x in ids(b) if x not in seen]
    return (head + tail)[:K]


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    import eval_recall as ev
    qrels = ev.load_qrels(a.qrels)
    queries = ev.load_queries(a.queries)
    qids = [q for q in queries if q in qrels]
    if a.sample:
        qids = qids[:: max(1, len(qids) // a.sample)][: a.sample]
    if a.limit:
        qids = qids[: a.limit]
    qids = qids[a.shard:: a.nshards]
    specs = full_grid() if a.grid == "full" else [s for s in a.grid.split(",") if s]
    eng = Engine(a.index, a.bm25_k1, a.bm25_b)
    print(f"shard {a.shard}/{a.nshards}: {len(qids)} questions x {len(specs)} expansion settings", flush=True)

    per = {"bm25": {}}
    feats = {}
    t0 = time.time()
    for i, qid in enumerate(qids):
        qm = eng.query_model(queries[qid])
        base = eng.search(qm)
        per["bm25"][qid] = ev.recall_scores(ids(base), qrels[qid])
        top = base[:10]
        feats[qid] = {"n_ent_top10": len({d["id"].rsplit("-", 1)[0] for d in top}),
                      "top1": base[0]["score"] if base else 0.0,
                      "gap1_10": (base[0]["score"] - base[min(9, len(base) - 1)]["score"]) / (base[0]["score"] or 1)
                      if base else 0.0,
                      "qlen": len(qm)}
        for s in specs:
            fb, sel, d, t, w = parse_spec(s)
            exp = eng.expand(qm, eng.feedback(base, fb, d), sel, t, w)
            run = eng.search(exp)
            n = spec_name(s)
            outs = {"prf": ids(run), "rrf": rrf(base, run), "comb": comb(base, run), "keep100": keep(base, run)}
            for mode, ranked in outs.items():
                per.setdefault(f"{n}_{mode}", {})[qid] = ev.recall_scores(ranked, qrels[qid])
            if i == 0:
                print(f"  {qid} {n}: +{sorted((x for x in exp if x not in qm), key=lambda x: -exp[x])[:10]}", flush=True)
        eng._tok_cache.clear()
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(qids)} questions, {el:.0f}s, ~{el / (i + 1) * (len(qids) - i - 1) / 60:.0f} min left", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    cfg = {"index": a.index, "queries": a.queries, "qrels": a.qrels, "bm25_k1": a.bm25_k1, "bm25_b": a.bm25_b}
    path = os.path.join(a.out_dir, f"shard{a.shard}of{a.nshards}.part.json")
    with open(path, "w") as f:
        json.dump({"config": cfg, "per": per, "features": feats}, f)
    print(f"saved {path} in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- merge / report
def cmd_merge(d):
    parts = sorted(glob.glob(os.path.join(d, "shard*.part.json")))
    if not parts:
        sys.exit(f"no shard files in {d}")
    per, feats, cfg = {}, {}, None
    for p in parts:
        with open(p) as f:
            x = json.load(f)
        cfg = x["config"]
        feats.update(x["features"])
        for v, pq in x["per"].items():
            per.setdefault(v, {}).update(pq)
    n = len(per["bm25"])
    for v, pq in per.items():
        if len(pq) != n:
            print(f"WARNING {v}: {len(pq)} of {n} questions")
        metrics = {m: 100 * sum(r[m] for r in pq.values()) / len(pq) for m in next(iter(pq.values()))}
        c = dict(cfg, variant=v, n_queries=len(pq), prf_fb_docs=0 if v == "bm25" else 1,
                 prf_fb_terms=0, prf_weight=0.0, prf_term_select=v)
        with open(os.path.join(d, f"{v}.json"), "w") as f:
            json.dump({"config": c, "metrics": metrics, "per_query": pq}, f)
    with open(os.path.join(d, "features.json"), "w") as f:
        json.dump(feats, f)
    print(f"merged {len(parts)} shards: {len(per)} variants x {n} questions -> {d}/<variant>.json")


def load_dir(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        if p.endswith("features.json") or ".part." in p:
            continue
        with open(p) as f:
            out[os.path.basename(p)[:-5]] = json.load(f)
    return out


def cmd_table(d, metric, top):
    runs = load_dir(d)
    base = runs["bm25"]["metrics"]
    rows = sorted(runs.items(), key=lambda kv: -kv[1]["metrics"][metric])
    cols = [f"entity_dedup@{k}" for k in KS] + [f"entity@{k}" for k in (100, 1000)]
    print(f"{len(runs)} runs, sorted by {metric}; first line = BM25, then differences to BM25 are in ()")
    print(f"{'variant':38s}" + "".join(f"{c.replace('entity_dedup', 'dedup'):>16s}" for c in cols))
    print(f"{'bm25':38s}" + "".join(f"{base[c]:16.2f}" for c in cols))
    for name, r in rows[:top]:
        if name == "bm25":
            continue
        m = r["metrics"]
        print(f"{name:38s}" + "".join(f"{m[c]:9.2f}({m[c] - base[c]:+5.2f})" for c in cols))


def cmd_best(d, metric, n):
    """Best expansion SPECs (fb:sel:d:t:w) by the best of their 4 final rankings."""
    runs = load_dir(d)
    best = {}
    for name, r in runs.items():
        if name == "bm25":
            continue
        stem, mode = name.rsplit("_", 1)
        v = r["metrics"][metric]
        if v > best.get(stem, (-1, ""))[0]:
            best[stem] = (v, mode)
    top = sorted(best.items(), key=lambda kv: -kv[1][0])[:n]
    specs = []
    for stem, _ in top:
        fb, sel, d_, t_, w_ = stem.split("_")
        specs.append(f"{fb}:{sel}:{d_[1:]}:{t_[1:]}:{w_[1:]}")
    print(",".join(specs))


def cmd_bestvariant(d, metric):
    """Name of the single best non-BM25 run (expansion setting + final ranking) by `metric`."""
    runs = {k: v for k, v in load_dir(d).items() if k != "bm25"}
    print(max(runs, key=lambda k: runs[k]["metrics"][metric]))


def cmd_ttest(paths):
    from scipy.stats import ttest_rel
    with open(paths[0]) as f:
        a = json.load(f)
    metrics = [f"entity_dedup@{k}" for k in KS] + [f"entity@{k}" for k in KS]
    rows = []
    for p in paths[1:]:
        with open(p) as f:
            b = json.load(f)
        q = sorted(set(a["per_query"]) & set(b["per_query"]))
        for m in metrics:
            xa = [a["per_query"][x][m] for x in q]
            xb = [b["per_query"][x][m] for x in q]
            diff = 100 * (sum(xb) - sum(xa)) / len(q)
            p_ = ttest_rel(xb, xa).pvalue if any(u != v for u, v in zip(xa, xb)) else 1.0
            better = sum(v > u for u, v in zip(xa, xb))
            worse = sum(v < u for u, v in zip(xa, xb))
            rows.append([os.path.basename(p)[:-5], m, 100 * sum(xa) / len(q), 100 * sum(xb) / len(q), diff,
                         better, worse, p_])
    # Holm-Bonferroni within each metric family (dedup / entity) over all compared runs and depths
    for fam in ("entity_dedup", "entity@"):
        idx = [i for i, r in enumerate(rows) if r[1].startswith(fam)]
        order = sorted(idx, key=lambda i: rows[i][7])
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(order) - rank) * rows[i][7]))
            rows[i].append(running)
    print(f"A = {paths[0]} ({len(q)} questions). p = paired two-sided t-test; p_holm = Holm over all "
          f"rows of the same metric family")
    print(f"{'B':38s}{'metric':18s}{'A':>7s}{'B':>7s}{'diff':>7s}{'B>A':>6s}{'B<A':>6s}{'p':>9s}{'p_holm':>9s}")
    for r in rows:
        star = " *" if r[8] < 0.05 else (" (*)" if r[7] < 0.05 else "")
        print(f"{r[0][:37]:38s}{r[1]:18s}{r[2]:7.2f}{r[3]:7.2f}{r[4]:+7.2f}{r[5]:6d}{r[6]:6d}{r[7]:9.4f}{r[8]:9.4f}{star}")
    print("* = significant after Holm, (*) = only uncorrected p < 0.05")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "merge":
        return cmd_merge(sys.argv[2])
    if cmd == "bestvariant":
        return cmd_bestvariant(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "entity_dedup@100")
    if cmd in ("table", "best"):
        p = argparse.ArgumentParser()
        p.add_argument("cmd"); p.add_argument("dir")
        p.add_argument("--metric", default="entity_dedup@100"); p.add_argument("--n", type=int, default=3)
        p.add_argument("--top", type=int, default=25)
        x = p.parse_args()
        return cmd_table(x.dir, x.metric, x.top) if cmd == "table" else cmd_best(x.dir, x.metric, x.n)
    if cmd == "ttest":
        return cmd_ttest(sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--qrels", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--bm25_k1", type=float, default=None)
    p.add_argument("--bm25_b", type=float, default=None)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--grid", default="full")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    cmd_run(p.parse_args())


if __name__ == "__main__":
    main()
