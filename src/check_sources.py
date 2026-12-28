"""Check the questions and target texts in the cleaned S and M histories. Optionally
check the English LongBench chunks and top 10 texts using a local copy of the
original splitter.
"""

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

from corpora import blocks, chunk200
from rank_bm25 import BM25Okapi
from shared import save

SPLITTER_SHA = "795d050c9de5e4a3a9c612432b875ba344f08d8f3b48a18a387fcfad230df0dd"


def histories(root):
    records = {}
    for name in ("longmemeval_s", "longmemeval_m"):
        questions = {}
        for b in blocks(root, name, "turn"):
            q = b.queries[0]
            targets = sorted(
                t for k, t in zip(b.docids, b.texts, strict=True) if k in q.gain
            )
            assert q.qid not in questions
            questions[q.qid] = (q.text, targets)
        records[name] = questions
    assert records["longmemeval_s"] == records["longmemeval_m"]
    assert len(records["longmemeval_s"]) == 419
    print("Questions and target texts agree for all 419 S and M pairs.")


def longbench(root, results, path):
    # Check the local splitter against the reviewed version before loading it.
    # This program does not download source code.
    if hashlib.sha256(path.read_bytes()).hexdigest() != SPLITTER_SHA:
        raise ValueError("splitter.py should be the version at commit 2e00731.")
    spec = importlib.util.spec_from_file_location("upstream_splitter", path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    with (results / "runs/longbench_chunk_bm25.csv").open(encoding="utf8") as f:
        rankings = {
            r["qid"]: json.loads(r["top10"])
            for r in csv.DictReader(f)
            if r["method"] == "chars"
        }
    checks = []
    with (
        zipfile.ZipFile(root / "longbench.zip") as z,
        z.open("data/passage_retrieval_en.jsonl") as f,
    ):
        for e in map(json.loads, f):
            with contextlib.redirect_stdout(io.StringIO()):
                docs = upstream.split_long_sentence(
                    e["context"], upstream.regex, chunk_size=200
                )
            assert docs == chunk200(e["context"])
            recovered = BM25Okapi(docs).get_top_n(
                query=e["input"], documents=docs, n=len(docs)
            )
            top = rankings[e["_id"]]
            assert [docs[int(k.split("-")[1])] for k in top] == recovered[:10]
            checks.append(
                {
                    "qid": e["_id"],
                    "chunks": len(docs),
                    "matching_chunks": len(docs),
                    "matching_top10": len(top),
                }
            )
    assert len(checks) == len(rankings) == 200
    save(results / "longbench_check.csv", checks)
    print(
        "Chunks and top 10 ranked texts agree for all 200 English passage questions."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--histories", action="store_true")
    p.add_argument(
        "--splitter",
        type=Path,
        help="path to a copy of splitter.py at commit 2e00731",
    )
    a = p.parse_args()
    if not (a.histories or a.splitter):
        p.error("Specify at least one of --histories and --splitter PATH.")
    if a.histories:
        histories(a.data)
    if a.splitter:
        longbench(a.data, a.results, a.splitter)
