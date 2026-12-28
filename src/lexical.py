"""Perform BM25 searches with a variety of options for splitting and preprocessing
the input texts. Other parameters to rank_bm25 are unchanged.
"""

import argparse
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import Stemmer
from corpora import blocks
from rank_bm25 import BM25Okapi
from shared import row, save

STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "if",
        "in",
        "into",
        "is",
        "it",
        "no",
        "not",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "will",
        "with",
    ]
)
STEM = Stemmer.Stemmer("english")
TOKEN = re.compile(r"\w+")
METHODS = ("space", "lower_space", "lower_ws", "words", "stop", "stem", "full")
DEFAULT = (
    "locomo/turn",
    "gorilla/api",
    "scifact/document",
    "nfcorpus/document",
    "longmemeval_s/turn",
    "longmemeval_m/turn",
    "locomo/session",
    "longmemeval_s/session",
    "longmemeval_m/session",
    "locomo_text/turn",
    "longbench/paragraph",
    "longbench/chunk",
)


def cut(s, method):
    if method == "chars":
        return s  # Treat the string as a sequence of individual characters.
    if method == "space":
        return s.split(" ")
    s = s.lower()
    if method == "lower_space":
        return s.split(" ")
    if method == "lower_ws":
        return s.split()
    if method not in METHODS:
        raise KeyError(method)
    t = TOKEN.findall(s)
    if method in ("stop", "full"):
        t = [w for w in t if w not in STOP]
    return STEM.stemWords(t) if method in ("stem", "full") else t


def process(job):
    ds, unit, b = job
    known = set(b.docids)
    assert len(known) == len(b.docids) == len(b.texts)
    assert all(q.gain and q.gain.keys() <= known for q in b.queries)
    rows = []
    for method in (("chars",) + METHODS) if ds == "longbench" else METHODS:
        index = BM25Okapi(
            [cut(text, method) for text in b.texts], k1=1.5, b=0.75, epsilon=0.25
        )
        for q in b.queries:
            scores = index.get_scores(cut(q.text, method))
            # Replicate the original argsort order. Also record nDCG when exact ties
            # are broken in the original document order.
            ranking = np.argsort(scores)[::-1]
            item = row(ds, unit, q, method, ranking, b.docids)
            stable = row(
                ds, unit, q, method, np.argsort(-scores, kind="stable"), b.docids
            )
            item.update(
                stable_ndcg10=stable["ndcg10"], stable_lme_ndcg10=stable["lme_ndcg10"]
            )
            rows.append(item)
        del index
    return rows


def run(a):
    with Pool(a.workers) as pool:
        for spec in a.sets:
            name, unit = spec.split("/")
            start = time.monotonic()
            jobs = ((name, unit, b) for b in blocks(a.data, name, unit))
            rows = []
            for i, batch in enumerate(pool.imap(process, jobs)):
                rows.extend(batch)
                if (i + 1) % 50 == 0:
                    print(f"Processed {i + 1} blocks for {spec} in {time.monotonic() - start:.1f} s", flush=True)
            save(Path(a.output) / f"{name}_{unit}_bm25.csv", rows)
            print(
                f"Searched {len(rows) // (len(METHODS) + (name == 'longbench'))} "
                f"questions for {spec} in {time.monotonic() - start:.1f} s",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--output", default="results/runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sets", nargs="+", default=DEFAULT)
    run(p.parse_args())
