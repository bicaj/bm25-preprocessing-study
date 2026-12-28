"""Produce tables of results for inspection and check the robustness of the conclusions."""

import argparse
from pathlib import Path

import numpy as np
from analyze import intervals, read
from shared import save

ALL = (
    "space",
    "lower_space",
    "lower_ws",
    "words",
    "stop",
    "stem",
    "full",
    "chars",
    "mini",
    "contriever",
    "stella",
)


def export(root):
    cells = {}
    for path in sorted((root / "runs").glob("*.csv")):
        for r in read(path):
            key = r["dataset"], r["unit"], r["qid"]
            cells.setdefault(key, {})[r["method"]] = r
    reranks = {}
    for path in sorted((root / "rerank").glob("*.csv")):
        for record in read(path):
            key = ("longmemeval_m", "turn", record["qid"])
            target = reranks.setdefault(key, {})
            source = record["candidates"]
            target[source + "_any3"] = record["any3"]
            target[source + "_top3_" + record["model"] + "_hit1"] = record["hit1_after"]
    rows = []
    for k, ms in sorted(cells.items()):
        meta = {
            m: ms["space"][m]
            for m in [
                "dataset",
                "unit",
                "qid",
                "cluster",
                "category",
                "documents",
                "targets",
            ]
        }
        for m in ALL:
            meta[m + "_ndcg10"] = ms.get(m, {}).get("ndcg10", "")
        for m in ("space", "full"):
            for metric in ("lme_ndcg10", "hit1", "any5", "all5"):
                meta[m + "_" + metric] = ms[m][metric]
        meta["delta_ndcg10"] = float(ms["full"]["ndcg10"]) - float(
            ms["space"]["ndcg10"]
        )
        meta["delta_lme_ndcg10"] = float(ms["full"]["lme_ndcg10"]) - float(
            ms["space"]["lme_ndcg10"]
        )
        for source in ("space", "full"):
            for suffix in (
                "any3",
                "top3_mini_hit1",
                "top3_contriever_hit1",
                "top3_stella_hit1",
            ):
                column = source + "_" + suffix
                meta[column] = reranks.get(k, {}).get(column, "")
        rows.append(meta)
    save(root / "query_scores.csv", rows)
    print(
        f"Written {len(rows):,} question/condition rows covering "
        f"{sum(len(m) for m in cells.values()):,} rankings."
    )
    # Leave out each conversation in turn. Give each remaining question equal weight.
    influence = []
    for ds in ["locomo", "locomo_text"]:
        sample = [r for r in rows if r["dataset"] == ds and r["unit"] == "turn"]
        if not sample:
            continue
        groups = np.array([r["cluster"] for r in sample])
        for g in sorted(set(groups)):
            for metric in ("ndcg10", "lme_ndcg10"):
                delta = np.array([r["delta_" + metric] for r in sample])
                influence.append(
                    {
                        "dataset": ds,
                        "conversation": g,
                        "metric": metric,
                        "n": int((groups == g).sum()),
                        "within": delta[groups == g].mean(),
                        "without": delta[groups != g].mean(),
                    }
                )
    if influence:
        save(root / "influence.csv", influence)
    # Calculate the interaction as the difference between two changes in score.
    factorial = []
    for ds, u in sorted({(k[0], k[1]) for k in cells}):
        for metric in ("ndcg10", "lme_ndcg10"):
            selected = [ms for k, ms in sorted(cells.items()) if k[:2] == (ds, u)]
            groups = [ms["space"]["cluster"] for ms in selected]
            cols = {
                m: np.array([float(ms[m][metric]) for ms in selected])
                for m in ("words", "stop", "stem", "full")
            }
            d = cols["full"] - cols["stem"] - cols["stop"] + cols["words"]
            lo, hi = intervals(d[:, None], groups)[0]
            factorial.append(
                dict(
                    dataset=ds,
                    unit=u,
                    metric=metric,
                    **{m: v.mean() for m, v in cols.items()},
                    interaction=d.mean(),
                    low=lo,
                    high=hi,
                )
            )
    save(root / "factorial.csv", factorial)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    export(p.parse_args().results)
