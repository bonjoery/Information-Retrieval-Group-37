"""
bm25_prf.py: pseudo-relevance feedback (RM3-style query expansion) on top of bm25.py.

It does NOT change bm25.py: the normal search stays bm25.bm25impl(query, k).
This file adds a second search function that

  1. runs the normal BM25 search and takes the top `fb_docs` passages ("feedback docs"),
  2. counts which words are frequent in those passages (weighted by how well each passage scored),
  3. keeps the `fb_terms` best new words (RM3: highest probability; rm3_idf: probability x IDF,
     which prefers rarer, more specific words; rocchio: largest weight in the average TF-IDF vector
     of the feedback passages),
  4. builds a weighted query:  weight * original words  +  (1 - weight) * expansion words,
  5. scores every passage again with BM25 for that weighted query and returns the top k.

Usage (same output format as bm25.bm25impl: list of {"id", "title", "text", "score"}):

    import bm25, bm25_prf
    bm25.INDEX = "/path/to/wiki_index_bm25"
    prf = bm25_prf.PRF(fb_docs=10, fb_terms=20, weight=0.5, term_select="rm3")
    docs = prf.search("Who founded Systems Limited?", k=10)

    # extra: see which words were added
    print(prf.expand("Who founded Systems Limited?"))
"""
import math
from collections import Counter

import bm25s
import numpy as np

import bm25

# The original BM25 search, captured at import time, so that the PRF search can still call it
# even when someone replaces bm25.bm25impl with PRF.search (run_search_o1_prf.py does that).
base_search = bm25.bm25impl


def _retriever():
    """The BM25 index that bm25.py loaded (loads it on first use)."""
    if bm25.retriever is None:
        base_search("warm up", k=1)
    return bm25.retriever


def _words(text):
    """Same tokenization as the index (lowercase, English stopwords removed, stemmed), as strings."""
    toks = bm25s.tokenize(text, stopwords="en", stemmer=bm25.stemmer, return_ids=False, show_progress=False)
    return toks[0] if toks else []


class PRF:
    def __init__(self, fb_docs=10, fb_terms=20, weight=0.5, term_select="rm3"):
        assert fb_docs > 0 and fb_terms >= 0 and 0.0 <= weight <= 1.0
        assert term_select in ("rm3", "rm3_idf", "rocchio")
        self.fb_docs = fb_docs          # how many top passages to learn from
        self.fb_terms = fb_terms        # how many expansion words to keep
        self.weight = weight            # weight of the ORIGINAL query (1.0 = no expansion = plain BM25)
        self.term_select = term_select  # "rm3", "rm3_idf" or "rocchio"

    def tag(self):
        """Short name for this setting, used for cache / output folders."""
        return f"prf_d{self.fb_docs}_t{self.fb_terms}_w{self.weight}_{self.term_select}"

    # ------------------------------------------------------------------ helpers
    def _df(self, r, tid):
        """Document frequency of token id `tid` = length of its posting list in the index."""
        indptr = r.scores["indptr"]
        return int(indptr[tid + 1] - indptr[tid])

    def _idf(self, r, tid):
        n, df = r.scores["num_docs"], self._df(r, tid)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    # ------------------------------------------------------------------ step 1-4
    def expand(self, query, feedback=None):
        """Return the weighted query as {word: weight} (weights sum to 1).
        `feedback` = result list of the first BM25 search (computed if not given)."""
        r = _retriever()
        vocab = r.vocab_dict

        # Original query: every query word gets weight count/len (a repeated word counts twice,
        # just like in normal BM25).
        q_words = [w for w in _words(query) if w in vocab and w != ""]
        if not q_words:
            return {}
        q_model = {w: c / len(q_words) for w, c in Counter(q_words).items()}

        if feedback is None:
            feedback = base_search(query, k=self.fb_docs)
        feedback = feedback[: self.fb_docs]
        if not feedback or self.weight >= 1.0 or self.fb_terms == 0:
            return q_model
        if self.term_select == "rocchio":
            return self._rocchio(r, vocab, q_words, feedback)

        # Each feedback passage gets a weight proportional to its BM25 score.
        total = sum(d["score"] for d in feedback)
        rel_model = Counter()   # P(w | R) = sum_D  P(D) * tf(w, D) / |D|
        for d in feedback:
            p_doc = d["score"] / total
            words = [w for w in _words(d["title"] + " " + d["text"]) if w in vocab and w != ""]
            if not words:
                continue
            for w, tf in Counter(words).items():
                rel_model[w] += p_doc * tf / len(words)

        # Pick the expansion words.
        if self.term_select == "rm3_idf":
            ranked = sorted(rel_model, key=lambda w: rel_model[w] * self._idf(r, vocab[w]), reverse=True)
        else:
            ranked = sorted(rel_model, key=rel_model.get, reverse=True)
        top = ranked[: self.fb_terms]
        z = sum(rel_model[w] for w in top)
        exp_model = {w: rel_model[w] / z for w in top}

        # RM3 interpolation: weight * original + (1 - weight) * expansion.
        final = Counter()
        for w, p in q_model.items():
            final[w] += self.weight * p
        for w, p in exp_model.items():
            final[w] += (1 - self.weight) * p
        return dict(final)

    def _rocchio(self, r, vocab, q_words, feedback):
        """Rocchio (gamma = 0):  q' = alpha * q + beta * (1/|D|) * sum_d d
        q and every feedback passage d are TF-IDF vectors (tf * idf), each scaled to length 1 (L2).
        alpha = weight, beta = 1 - weight. The centroid keeps only its `fb_terms` largest words.
        Both parts are scaled to sum 1 before mixing (same scale as RM3), then BM25 is run again
        with these word weights."""
        def tfidf_unit(words):
            v = {w: c * self._idf(r, vocab[w]) for w, c in Counter(words).items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            return {w: x / norm for w, x in v.items()}

        q_vec = tfidf_unit(q_words)
        centroid = Counter()
        for d in feedback:
            words = [w for w in _words(d["title"] + " " + d["text"]) if w in vocab and w != ""]
            if words:
                for w, x in tfidf_unit(words).items():
                    centroid[w] += x / len(feedback)
        top = dict(centroid.most_common(self.fb_terms))
        zq, zc = sum(q_vec.values()), sum(top.values()) or 1.0
        final = Counter()
        for w, x in q_vec.items():
            final[w] += self.weight * x / zq
        for w, x in top.items():
            final[w] += (1 - self.weight) * x / zc
        return dict(final)

    # ------------------------------------------------------------------ step 5
    def score_weighted(self, weighted_query, k=10):
        """BM25 with a weight per query word: score(D) = sum_w weight(w) * BM25(w, D).
        Uses the scores bm25s pre-computed in the index (one posting list per word)."""
        r = _retriever()
        s = r.scores
        data, indices, indptr, n_docs = s["data"], s["indices"], s["indptr"], s["num_docs"]
        acc = np.zeros(n_docs, dtype=np.float32)
        for w, wt in weighted_query.items():
            tid = r.vocab_dict[w]
            a, b = int(indptr[tid]), int(indptr[tid + 1])
            if b > a:
                acc[indices[a:b]] += np.float32(wt) * data[a:b]

        k = min(k, n_docs)
        top = np.argpartition(-acc, k - 1)[:k] if k < n_docs else np.arange(n_docs)
        top = top[np.argsort(-acc[top], kind="stable")]
        docs = []
        for i in top:
            if acc[i] <= 0:          # same rule as bm25impl: score 0 = nothing matched
                break
            d = r.corpus[int(i)]
            docs.append({"id": d["id"], "title": d["title"], "text": d["text"], "score": float(acc[i])})
        return docs

    def search(self, query, k=10):
        """Drop-in replacement for bm25.bm25impl(query, k) with PRF."""
        weighted = self.expand(query)
        if not weighted:
            return []
        return self.score_weighted(weighted, k=k)


if __name__ == "__main__":
    # python bm25_prf.py /path/to/wiki_index_bm25 "your query" [fb_docs fb_terms weight term_select]
    import sys
    bm25.INDEX = sys.argv[1]
    q = sys.argv[2]
    a = sys.argv[3:]
    prf = PRF(int(a[0]) if a else 10, int(a[1]) if len(a) > 1 else 20,
              float(a[2]) if len(a) > 2 else 0.5, a[3] if len(a) > 3 else "rm3")
    w = prf.expand(q)
    print("Weighted query:", ", ".join(f"{t}:{v:.3f}" for t, v in sorted(w.items(), key=lambda x: -x[1])))
    for rank, d in enumerate(prf.search(q, k=5), 1):
        print(f"Rank {rank} ({d['score']:.3f}) [{d['id']}] {d['title']}: {d['text'][:150]}")
