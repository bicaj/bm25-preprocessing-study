"""Re-rank the top 3 turns returned by each of the two BM25 variants for all 419
questions in LongMemEval-M. Encode identical strings once per model. A turn can
appear in both lists, but each list of 3 is re-ranked separately.
"""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from corpora import blocks
from shared import save


def prepare(data, runs):
    p = Path(runs) / "longmemeval_m_turn_bm25.csv"
    with p.open(encoding="utf8") as f:
        candidates = {
            (r["qid"], r["method"]): json.loads(r["top10"])[:3]
            for r in csv.DictReader(f)
            if r["method"] in ("space", "full")
        }
    samples = []
    for b in blocks(data, "longmemeval_m", "turn"):
        q = b.queries[0]
        texts = dict(zip(b.docids, b.texts))
        lists = {m: candidates[q.qid, m] for m in ("space", "full")}
        samples.append((q, lists, {k: texts[k] for ids in lists.values() for k in ids}))
    assert len(samples) == 419 and len(candidates) == 838
    return samples


def unique_inputs(pool):
    """Keep the first occurrence of each text across questions and candidate turns."""
    return list(
        dict.fromkeys(
            [q.text for q, _, _ in pool]
            + [t for _, _, docs in pool for t in docs.values()]
        )
    )


def run(a):
    start = time.monotonic()
    pool = prepare(a.data, a.runs)
    inputs = unique_inputs(pool)
    print(len(inputs), "unique strings to encode", flush=True)
    if a.count_only:
        return

    from dense import Encoder

    for m in a.model:
        enc = Encoder(m, a.models, a.threads)
        vec = {}
        for j in range(0, len(inputs), 512):
            batch = inputs[j : j + 512]
            if a.cache:
                key = hashlib.sha256(
                    json.dumps([m, batch], ensure_ascii=False).encode()
                ).hexdigest()
                checkpoint = Path(a.cache) / f"{m}-{j}-{key}.npy"
                checkpoint.parent.mkdir(exist_ok=True, parents=True)
                if checkpoint.is_file():
                    embeds = np.load(checkpoint, allow_pickle=False)
                else:
                    embeds = enc.encode(batch)
                    with checkpoint.with_suffix(".tmp").open("wb") as f:
                        np.save(f, embeds, allow_pickle=False)
                    os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
            else:
                embeds = enc.encode(batch)
            vec.update(zip(batch, embeds, strict=True))
            print(f"{len(vec)} strings ready for {m}, {time.monotonic() - start:.1f} s elapsed", flush=True)
        rows = []
        for q, lists, docs in pool:
            for method, ids in lists.items():
                scores = np.stack([vec[docs[k]] for k in ids]) @ vec[q.text]
                top = [ids[i] for i in np.argsort(-scores, kind="stable")]
                rows.append(
                    {
                        "qid": q.qid,
                        "category": q.category,
                        "model": m,
                        "candidates": method,
                        "hit1_before": int(ids[0] in q.gain),
                        "any3": int(bool(set(ids) & q.gain.keys())),
                        "hit1_after": int(top[0] in q.gain),
                        "before": json.dumps(ids, separators=(",", ":")),
                        "after": json.dumps(top, separators=(",", ":")),
                        "scores_in_input_order": json.dumps(scores.tolist()),
                    }
                )
        save(Path(a.output) / f"{m}.csv", rows)
        del enc, vec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--count-only",
        action="store_true",
        help="count distinct input texts without loading a model or writing results",
    )
    p.add_argument(
        "--cache",
        help="directory for local batches of embeddings, one version per model",
    )
    p.add_argument("--data", default="data")
    p.add_argument("--models", default="models")
    p.add_argument("--runs", default="results/runs")
    p.add_argument("--output", default="results/rerank")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--model",
        nargs="+",
        choices=["stella", "mini", "contriever"],
        default=["stella"],
    )
    run(p.parse_args())
