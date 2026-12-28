"""Compare BM25 scores with the earlier project summaries. For each of the 186 Gorilla
questions, compare the top API in the rerun with the one in the released results.
"""

import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np
from corpora import gorilla
from rank_bm25 import BM25Okapi
from shared import save


def check_gorilla(data, out):
    b = next(gorilla(data))
    calls = {
        json.loads(s)["api_call"]: i
        for i, s in enumerate(
            (data / "torchhub_api.jsonl").read_text(encoding="utf8").splitlines()
        )
    }
    expected = {}
    with (data / "torchhub_bm25.jsonl").open(encoding="utf8") as f:
        for item in map(json.loads, f):
            # Parse the API description as a string literal without executing any API calls.
            value = (
                item["text"]
                .split("[Document(page_content=")[-1]
                .split(", metadata={})]")[0]
            )
            ref = ast.literal_eval(ast.literal_eval(value))
            expected[str(item["question_id"])] = calls[ref["api_call"]]
    with (out / "runs/gorilla_api_bm25.csv").open(encoding="utf8") as f:
        first = {
            r["qid"]: json.loads(r["top10"])[0]
            for r in csv.DictReader(f)
            if r["method"] == "space"
        }
    index = BM25Okapi([s.split(" ") for s in b.texts])
    details = []
    for q in b.queries:
        scores = index.get_scores(q.text.split(" "))
        i = expected[q.qid]
        winner = int(np.argsort(scores)[-1])
        assert first[q.qid] == b.docids[winner]
        details.append(
            {
                "qid": q.qid,
                "released": b.docids[i],
                "rerun": b.docids[winner],
                "agree": int(i == winner),
                "released_at_max": int(scores[i] == scores.max()),
                "tied_at_max": int((scores == scores.max()).sum()),
                "released_hit": int(b.docids[i] in q.gain),
                "rerun_hit": int(b.docids[winner] in q.gain),
            }
        )
    save(out / "gorilla_check.csv", details)
    print(
        f"Gorilla returned the same top API in {sum(r['agree'] for r in details)} "
        f"of {len(details)} questions. The released API had the maximum score in "
        f"{sum(r['released_at_max'] for r in details)} cases, including ties."
    )
    print(
        f"The target API ranked first {sum(r['released_hit'] for r in details)} "
        f"times in the released run and {sum(r['rerun_hit'] for r in details)} times in the rerun."
    )


def prior(root):
    original = root.parent / "original"
    with (root / "means.csv").open(encoding="utf8") as f:
        rows = {(r["dataset"], r["unit"], r["method"]): r for r in csv.DictReader(f)}
    diffs = []
    for name in ("locomo", "longmemeval_s", "longmemeval_m"):
        data = json.loads(
            (original / f"results_{name}.json").read_text(encoding="utf8")
        )
        for unit, v in data.items():
            for k, m in enumerate(["space", "lower_ws", "words", "full"]):
                old = list(v["mean"].values())[k]
                new = rows[name, unit, m]
                assert int(new["n"]) == v["n"]
                for a, b in [
                    ("lme_ndcg10", "ndcg@10"),
                    ("any5", "recall_any@5"),
                    ("all5", "recall_all@5"),
                ]:
                    diffs.append(
                        {
                            "dataset": name,
                            "unit": unit,
                            "method": m,
                            "metric": a,
                            "reported": old[b],
                            "rerun": new[a],
                            "difference": float(new[a]) - old[b],
                        }
                    )
    save(root / "prior_check.csv", diffs)
    for ds in ("locomo", "longmemeval_s", "longmemeval_m"):
        print(
            f"Maximum absolute discrepancy between means for {ds} =",
            max(abs(r["difference"]) for r in diffs if r["dataset"] == ds),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args()
    prior(a.results)
    check_gorilla(a.data, a.results)
