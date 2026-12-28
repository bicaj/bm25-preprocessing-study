"""Compute scores and write results in a standard format. The ranking files contain
IDs and relevance grades without the actual question or document text.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np

STD = 1 / np.log2(np.arange(2, 12))
LME = np.r_[1.0, 1 / np.log2(np.arange(2, 11))]


def score(ids, gold, weights):
    rel = np.array([gold.get(d, 0) for d in ids[:10]], dtype=float)
    ideal = np.array(sorted(gold.values(), reverse=True)[:10], dtype=float)
    if not len(ideal) or not ideal[0]:
        raise ValueError("No positive relevance labels for this question.")
    return float((rel @ weights[: len(rel)]) / (ideal @ weights[: len(ideal)]))


def row(ds, unit, q, model, ranking, ids):
    top = [ids[int(j)] for j in ranking[:10]]
    first5 = set(top[:5])
    return {
        "dataset": ds,
        "unit": unit,
        "qid": q.qid,
        "cluster": q.cluster,
        "category": q.category,
        "method": model,
        "documents": len(ids),
        "targets": len(q.gain),
        "ndcg10": score(top, q.gain, STD),
        "lme_ndcg10": score(top, q.gain, LME),
        "hit1": int(top[0] in q.gain),
        "any5": int(bool(first5 & q.gain.keys())),
        "all5": int(q.gain.keys() <= first5),
        "top10": json.dumps(top, separators=(",", ":")),
        "gold": json.dumps(q.gain, sort_keys=True, separators=(",", ":")),
    }


def save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No results")
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
