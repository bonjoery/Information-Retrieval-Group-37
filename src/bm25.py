import json
import os
import sys

import bm25s
import Stemmer   # pip install PyStemmer
from tqdm import tqdm

CORPUS = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten_partial.jsonl"
INDEX = "wiki_index_bm25"

# Same tokenization for corpus and queries: lowercase, English stopwords removed, stemmed
stemmer = Stemmer.Stemmer("english")


def tokenize(texts, show_progress=False):
    return bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=show_progress)


def build_index():
    """Run ONCE: reads the whole corpus, builds the index and saves it to INDEX/."""
    metadata_corpus = []
    # progress bar over the file size (GB read), since the number of lines isn't known in advance
    with open(CORPUS, "rb") as f, tqdm(total=os.path.getsize(CORPUS), unit="B", unit_scale=True,
                                       desc="Reading corpus", mininterval=30) as bar:
        for line in f:                       # one passage per line
            p = json.loads(line)
            metadata_corpus.append({"id": p["id"], "title": p["title"], "text": p["contents"]})
            bar.update(len(line))
    print(f"Read {len(metadata_corpus):,} passages", flush=True)

    corpus_tokens = tokenize([doc["title"] + " " + doc["text"] for doc in metadata_corpus], show_progress=True)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)
    retriever.save(INDEX, corpus=metadata_corpus)   # save the passages too, so search can return them
    print(f"Index saved to {INDEX}/")


retriever = None


def bm25impl(query, k=10):
    """Search the saved index. Loads it on the first call only.
    Returns a list of {"id", "title", "text", "score"}, best first."""
    global retriever
    if retriever is None:
        retriever = bm25s.BM25.load(INDEX, load_corpus=True, mmap=True)

    k = min(k, retriever.scores["num_docs"])   # can't ask for more results than passages
    results, scores = retriever.retrieve(tokenize(query), k=k, show_progress=False)

    docs = []
    for doc, score in zip(results[0], scores[0]):
        if score > 0:                        # score 0 = no query word matched
            docs.append({"id": doc["id"], "title": doc["title"], "text": doc["text"], "score": float(score)})
    return docs


if __name__ == "__main__":
    # python bm25.py build              -> build the index (once)
    # python bm25.py "your query here"  -> test a search
    if sys.argv[1] == "build":
        build_index()
    else:
        for rank, doc in enumerate(bm25impl(sys.argv[1], k=5), start=1):
            print(f"Rank {rank} (score: {doc['score']:.2f}): [{doc['id']}] {doc['title']}")
            print(f"   {doc['text'][:200]}\n")
