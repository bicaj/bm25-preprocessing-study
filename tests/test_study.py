"""Various tests and consistency checks on output from programs in src/."""

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze import intervals, verify
from corpora import Query
from lexical import METHODS, STOP, cut
from rerank import unique_inputs
from shared import LME, STD, score


def table(path):
    with (ROOT / "results" / path).open(encoding="utf8") as handle:
        yield from csv.DictReader(handle)


class Methods(unittest.TestCase):
    def test_unique_reranking_inputs(self):
        # Different IDs can contain the same text, including a question itself.
        first = Query("1", "1", "test", "When?", {})
        second = Query("2", "2", "test", "Where?", {})
        pool = [
            (first, {}, {"a": "Monday", "b": "When?"}),
            (second, {}, {"c": "Monday", "d": "Here"}),
        ]
        self.assertEqual(unique_inputs(pool), ["When?", "Where?", "Monday", "Here"])

    def test_split(self):
        s = "The  CATS,\nnot a_test."
        self.assertEqual(cut(s, "space"), ["The", "", "CATS,\nnot", "a_test."])
        self.assertEqual(cut(s, "lower_space"), ["the", "", "cats,\nnot", "a_test."])
        self.assertEqual(cut(s, "lower_ws"), ["the", "cats,", "not", "a_test."])
        self.assertEqual(cut(s, "words"), ["the", "cats", "not", "a_test"])
        self.assertEqual(cut(s, "chars"), s)

    def test_switches(self):
        self.assertEqual(len(STOP), 33)
        text = "The cats"
        self.assertEqual(cut(text, "words"), ["the", "cats"])
        self.assertEqual(cut(text, "stop"), ["cats"])
        self.assertEqual(cut(text, "stem"), ["the", "cat"])
        self.assertEqual(cut(text, "full"), ["cat"])

    def test_discounts(self):
        self.assertEqual(score(["x", "a"], {"a": 1}, LME), 1)
        self.assertAlmostEqual(score(["x", "a"], {"a": 1}, STD), 1 / np.log2(3))
        self.assertEqual(score(list("abcdefghijk"), {"k": 1}, STD), 0)
        self.assertAlmostEqual(
            score(["a", "b"], {"a": 1, "b": 2}, STD),
            (1 + 2 / np.log2(3)) / (2 + 1 / np.log2(3)),
        )
        with self.assertRaises(ValueError):
            score(["a"], {}, STD)

    def test_cluster_is_resampled_whole(self):
        diffs = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
        np.testing.assert_allclose(
            intervals(diffs, ["a", "a", "a"], n=101), [[1, 1], [2, 2]]
        )
        np.testing.assert_allclose(
            intervals(diffs, ["a", "a", "b"], n=501), [[0.5, 2], [1, 4]]
        )


class Archive(unittest.TestCase):
    def test_coverage(self):
        specs = {
            ("longmemeval_s", "turn"): 419,
            ("longmemeval_s", "session"): 419,
            ("longmemeval_m", "turn"): 419,
            ("longmemeval_m", "session"): 419,
            ("locomo", "turn"): 1533,
            ("locomo_text", "turn"): 1533,
            ("locomo", "session"): 1536,
            ("longbench", "chunk"): 200,
            ("longbench", "paragraph"): 200,
            ("scifact", "document"): 300,
            ("nfcorpus", "document"): 323,
            ("gorilla", "api"): 186,
        }
        expected = {}
        for (ds, u), n in specs.items():
            extra = (
                ("chars",)
                if ds == "longbench"
                else ("mini", "contriever", "stella")
                if (ds, u) in {("locomo", "turn"), ("gorilla", "api")}
                else ()
            )
            for m in (*METHODS, *extra):
                expected[ds, u, m] = n
        rows = list(table("means.csv"))
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(
            {(r["dataset"], r["unit"], r["method"]): int(r["n"]) for r in rows},
            expected,
        )
        keys = [(r["dataset"], r["unit"], r["qid"]) for r in table("query_scores.csv")]
        self.assertEqual(len(set(keys)), sum(specs.values()))
        self.assertEqual(len(keys), sum(specs.values()))

    def test_primary(self):
        rows = [
            r
            for r in table("runs/longmemeval_m_turn_bm25.csv")
            if r["method"] in ("space", "full")
        ]
        for r in rows:
            verify(r)
        for m, mean, hits in [
            ("space", 0.4346503131983145, 240),
            ("full", 0.6273636769395396, 335),
        ]:
            part = [r for r in rows if r["method"] == m]
            self.assertEqual(len({r["qid"] for r in part}), 419)
            self.assertEqual(sum(int(r["any5"]) for r in part), hits)
            self.assertAlmostEqual(
                np.mean([float(r["lme_ndcg10"]) for r in part]), mean, places=10
            )

    def test_wide_reranking(self):
        rows = list(table("query_scores.csv"))
        for method, n in (("space", 163), ("full", 204)):
            key = method + "_top3_stella_hit1"
            present = [r for r in rows if r[key] != ""]
            self.assertEqual(len(present), 419)
            self.assertTrue(
                all(
                    r["dataset"] == "longmemeval_m" and r["unit"] == "turn"
                    for r in present
                )
            )
            self.assertEqual(sum(int(r[key]) for r in present), n)

    def test_reranking(self):
        base = {
            (r["qid"], r["method"]): json.loads(r["top10"])[:3]
            for r in table("runs/longmemeval_m_turn_bm25.csv")
            if r["method"] in ("space", "full")
        }
        for m in ("mini", "contriever", "stella"):
            rows = list(table(f"rerank/{m}.csv"))
            self.assertEqual(len(rows), 838)
            self.assertEqual({(r["qid"], r["candidates"]) for r in rows}, set(base))
            for r in rows:
                ids = base[r["qid"], r["candidates"]]
                self.assertEqual(json.loads(r["before"]), ids)
                scores = json.loads(r["scores_in_input_order"])
                self.assertEqual(
                    json.loads(r["after"]),
                    [ids[i] for i in sorted(range(3), key=lambda i: -scores[i])],
                )


if __name__ == "__main__":
    unittest.main()
