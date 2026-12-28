"""Recompute mean scores, paired differences and 95% confidence intervals for the
differences directly from individual rows of results.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from shared import LME, STD, save, score

METRICS = ["ndcg10", "lme_ndcg10", "hit1", "any5", "all5"]
CONTRASTS = [
    ("full", "space"),
    ("lower_space", "space"),
    ("lower_ws", "lower_space"),
    ("words", "lower_ws"),
    ("words", "space"),
    ("stop", "words"),
    ("stem", "words"),
    ("full", "stem"),
    ("full", "stop"),
    ("full", "words"),
    ("full", "chars"),
    ("space", "chars"),
]
MODELS = ["mini", "contriever", "stella"]
for model in MODELS:
    CONTRASTS.extend([("space", model), ("full", model), ("words", model)])
CONTRASTS.extend([("stella", "contriever"), ("stella", "mini")])


def intervals(differences, groups, n=10000, seed=0):
    """Resample groups of questions to estimate confidence intervals for paired mean
    differences. Each column contains the differences for one comparison.
    """
    keys, g = np.unique(groups, return_inverse=True)
    k = len(keys)
    ns = np.bincount(g)
    totals = np.zeros((k, differences.shape[1]))
    np.add.at(totals, g, differences)
    rng = np.random.default_rng(seed)
    means = []
    for j in range(0, n, 256):
        m = min(256, n - j)
        draws = rng.integers(0, k, (m, k))
        counts = np.bincount(
            (draws + np.arange(m)[:, None] * k).ravel(), minlength=m * k
        ).reshape(m, k)
        means.append((counts @ totals) / (counts @ ns)[:, None])
    return np.percentile(np.vstack(means), [2.5, 97.5], axis=0).T


def effects(ds, unit, qids, groups, arrays, contrasts, metrics):
    tests = [
        (a, b, m)
        for m in metrics
        for a, b in contrasts
        if a in arrays and b in arrays and m in arrays[a] and m in arrays[b]
    ]
    if not tests:
        return []
    diff = np.column_stack([arrays[a][m] - arrays[b][m] for a, b, m in tests])
    ci = intervals(diff, groups)
    out = []
    for j, ((a, b, m), (low, high)) in enumerate(zip(tests, ci)):
        v = diff[:, j]
        out.append(
            {
                "dataset": ds,
                "unit": unit,
                "metric": m,
                "left": a,
                "right": b,
                "n": len(qids),
                "clusters": len(set(groups)),
                "delta": float(v.mean()),
                "low": low,
                "high": high,
                "wins": int((v > 1e-12).sum()),
                "ties": int((np.abs(v) <= 1e-12).sum()),
                "losses": int((v < -1e-12).sum()),
            }
        )
    return out


def read(path):
    with path.open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def verify(r):
    top = json.loads(r["top10"])
    gold = json.loads(r["gold"])
    assert len(top) == min(10, int(r["documents"])) and len(set(top)) == len(top)
    assert len(gold) == int(r["targets"])
    for metric, w in [("ndcg10", STD), ("lme_ndcg10", LME)]:
        val = score(top, gold, w)
        assert abs(float(r[metric]) - val) < 1e-12 and 0 <= val <= 1.000000000001
    assert int(r["hit1"]) == int(top[0] in gold)
    assert int(r["any5"]) == int(bool(set(top[:5]) & gold.keys()))
    assert int(r["all5"]) == int(gold.keys() <= set(top[:5]))


def summarize(root):
    measures = METRICS + ["stable_ndcg10", "stable_lme_ndcg10"]
    allrows = {}
    for path in sorted((root / "runs").glob("*.csv")):
        for r in read(path):
            verify(r)
            key = r["dataset"], r["unit"]
            qs = allrows.setdefault(key, {}).setdefault(r["method"], {})
            assert r["qid"] not in qs
            qs[r["qid"]] = r
    means, comparisons, breakdowns, clusters = [], [], [], []
    saved = {}
    for (ds, unit), data in sorted(allrows.items()):
        base = data["space"]
        ids = sorted(base)
        groups = np.array([base[q]["cluster"] for q in ids])
        cats = np.array([base[q]["category"] for q in ids])
        x = {}
        for name, mapping in sorted(data.items()):
            assert set(mapping) == set(ids), f"No corresponding result for some questions in {ds}/{unit}/{name}"
            assert all(
                all(
                    mapping[q][k] == base[q][k]
                    for k in ("gold", "category", "cluster", "documents")
                )
                for q in ids
            )
            v = {
                m: np.array([float(mapping[q][m]) for q in ids])
                for m in measures
                if m in mapping[ids[0]]
            }
            x[name] = v
            means.append(
                dict(
                    dataset=ds,
                    unit=unit,
                    method=name,
                    n=len(ids),
                    clusters=len(set(groups)),
                    **{m: float(v[m].mean()) if m in v else "" for m in measures},
                )
            )
        comparisons.extend(effects(ds, unit, ids, groups, x, CONTRASTS, measures))
        if ds in ("longmemeval_m", "longmemeval_s"):
            saved[ds, unit] = ids, x
        for category in sorted(set(cats)):
            ix = cats == category
            for name, values in x.items():
                breakdowns.append(
                    dict(
                        dataset=ds,
                        unit=unit,
                        category=category,
                        n=int(ix.sum()),
                        method=name,
                        **{m: values[m][ix].mean() for m in METRICS},
                    )
                )
        if ds.startswith("locomo"):
            for g in sorted(set(groups)):
                ix = groups == g
                for name, values in x.items():
                    clusters.append(
                        dict(
                            dataset=ds,
                            unit=unit,
                            conversation=g,
                            n=int(ix.sum()),
                            method=name,
                            **{m: values[m][ix].mean() for m in METRICS},
                        )
                    )
    for unit in ["turn", "session"]:
        if all((d, unit) in saved for d in ("longmemeval_s", "longmemeval_m")):
            gains = {}
            for suffix in ("s", "m"):
                q, vals = saved["longmemeval_" + suffix, unit]
                if suffix == "s":
                    ids = q
                assert q == ids
                gains[suffix] = {m: vals["full"][m] - vals["space"][m] for m in METRICS}
            comparisons.extend(
                effects(
                    "paired_history_gain", unit, ids, ids, gains, [("m", "s")], METRICS
                )
            )
    save(root / "means.csv", means)
    save(root / "contrasts.csv", comparisons)
    save(root / "by_category.csv", breakdowns)
    if clusters:
        save(root / "by_conversation.csv", clusters)
    print(f"Checked {len(means)} sets of means and {len(comparisons)} paired differences.")
    rerank = []
    within = []
    for file in sorted((root / "rerank").glob("*.csv")):
        x = {}
        for r in read(file):
            key = r["qid"]
            ds = "longmemeval_m", "turn"
            bm = allrows[ds][r["candidates"]][key]
            a, b = json.loads(r["before"]), json.loads(r["after"])
            gold = json.loads(bm["gold"])
            assert a == json.loads(bm["top10"])[:3] and sorted(a) == sorted(b)
            scores = np.asarray(json.loads(r["scores_in_input_order"]))
            assert scores.shape == (3,) and np.isfinite(scores).all()
            assert b == [a[i] for i in np.argsort(-scores, kind="stable")]
            assert r["category"] == bm["category"]
            assert int(r["hit1_after"]) == int(b[0] in gold)
            assert int(r["any3"]) == int(bool(set(a) & gold.keys()))
            assert int(r["hit1_before"]) == int(bm["hit1"])
            assert r["model"] == file.stem
            assert key not in x.setdefault(r["candidates"], {})
            x[r["candidates"]][key] = r
        ids = sorted(allrows[ds]["space"])
        assert all(sorted(x[k]) == ids for k in ["space", "full"])
        metrics = ["hit1_before", "hit1_after", "any3"]
        v = {
            k: {m: np.array([float(w[q][m]) for q in ids]) for m in metrics}
            for k, w in x.items()
        }
        for e in effects(
            "longmemeval_m", "turn", ids, ids, v, [("full", "space")], metrics
        ):
            rerank.append(
                dict(
                    model=file.stem,
                    space_mean=v["space"][e["metric"]].mean(),
                    full_mean=v["full"][e["metric"]].mean(),
                    **e,
                )
            )
        for method in ("space", "full"):
            arms = {
                arm: {"hit1": v[method]["hit1_" + arm]} for arm in ("before", "after")
            }
            for e in effects(
                "longmemeval_m", "turn", ids, ids, arms, [("after", "before")], ["hit1"]
            ):
                within.append(
                    dict(
                        model=file.stem,
                        candidates=method,
                        before_mean=arms["before"]["hit1"].mean(),
                        after_mean=arms["after"]["hit1"].mean(),
                        **e,
                    )
                )
    if rerank:
        save(root / "reranking_summary.csv", rerank)
        save(root / "reranking_vs_bm25.csv", within)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    summarize(p.parse_args().results)
