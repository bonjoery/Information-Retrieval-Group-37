"""
bm25_params.py: change BM25's k1 and b on an EXISTING bm25s index, without re-indexing.

Why this works: bm25s stores, for every (word, passage) pair, the final score
    s = idf(word) * tf / (tf + K_d),     K_d = k1 * (1 - b + b * len_d / avg_len)
In every passage at least one word occurs exactly once (tf = 1), so for that word s/idf = 1 / (1 + K_d).
The SMALLEST s/idf in a passage therefore gives K_d, and with K_d every tf can be recovered:
    tf = x * K_d / (1 - x),   x = s / idf.
From K_d and the old k1, b we also get len_d / avg_len, so we can compute the scores for any new k1, b.
The script reports how close the recovered tf values are to whole numbers, as a check.

Usage (after the index is loaded by bm25.py):
    import bm25, bm25_params
    bm25.bm25impl("warm up", k=1)
    bm25_params.set_k1_b(bm25.retriever, k1=0.9, b=0.4)
"""
import math
import time

import numpy as np


def set_k1_b(retriever, k1, b, verbose=True):
    t0 = time.time()
    s = retriever.scores
    data, indices, indptr, n_docs = s["data"], s["indices"], s["indptr"], s["num_docs"]
    k1_old, b_old = float(retriever.k1), float(retriever.b)
    if (k1, b) == (k1_old, b_old):
        return
    method = getattr(retriever, "method", "lucene")
    if method not in ("lucene", "robertson"):
        raise ValueError(f"only works for the lucene/robertson BM25 variants, index uses {method}")

    df = np.diff(np.asarray(indptr)).astype(np.float64)
    if getattr(retriever, "idf_method", "lucene") != "lucene":
        raise ValueError("only works for lucene idf")
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    word_of_entry = np.repeat(np.arange(len(df), dtype=np.int32), np.diff(np.asarray(indptr)))

    x = np.asarray(data, dtype=np.float32) / idf[word_of_entry]          # tf / (tf + K_d)
    del word_of_entry
    x = np.clip(x, 1e-9, 1 - 1e-6)
    idx = np.asarray(indices)
    min_x = np.full(n_docs, np.inf, dtype=np.float32)
    np.minimum.at(min_x, idx, x)
    K = 1.0 / min_x - 1.0                                                # K_d per passage (tf=1 word)
    tf = x * K[idx] / (1.0 - x)
    frac_int = float(np.mean(np.abs(tf - np.round(tf)) < 0.05))
    tf = np.maximum(np.round(tf), 1.0).astype(np.float32)

    rel_len = (K / k1_old - (1 - b_old)) / b_old                         # len_d / avg_len
    K_new = (k1 * (1 - b + b * rel_len)).astype(np.float32)
    # recompute idf per entry again (cheaper than keeping the big array around)
    word_of_entry = np.repeat(np.arange(len(df), dtype=np.int32), np.diff(np.asarray(indptr)))
    new = idf[word_of_entry] * tf / (tf + K_new[idx])
    del word_of_entry, tf, x
    s["data"] = new.astype(np.float32)
    retriever.k1, retriever.b = k1, b
    if verbose:
        print(f"BM25 rescored from k1={k1_old}, b={b_old} to k1={k1}, b={b} in {time.time() - t0:.0f}s; "
              f"check: {frac_int:.1%} of recovered term frequencies are whole numbers (should be ~100%)",
              flush=True)
