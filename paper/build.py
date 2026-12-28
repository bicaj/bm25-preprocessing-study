"""Produce the 6-page paper using comparison and reranking figures from the CSV files."""

import csv
import json
from pathlib import Path

import typst

root = Path(__file__).resolve().parents[1]
results = root / "results"


def rows(filename):
    p = results / filename
    if not p.exists():
        return []
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


models = ("mini", "contriever", "stella")
means = {
    r["dataset"] + "_" + r["method"]: f"{float(r['ndcg10']):.3f}"
    for r in rows("means.csv")
    if r["unit"] in ("turn", "api") and r["dataset"] in ("locomo", "gorilla")
}
rerank = {}
for r in rows("reranking_summary.csv"):
    if r["metric"] != "hit1_after":
        continue
    rerank[r["model"]] = [
        f"{float(r[k]) * 100:.1f}%" for k in ("space_mean", "full_mean")
    ] + [
        f"{float(r['delta']) * 100:+.1f}",
        f"[{float(r['low']) * 100:+.1f}, {float(r['high']) * 100:+.1f}]",
    ]
for dataset in ("gorilla", "locomo"):
    for system in ("space", "full", *models):
        if f"{dataset}_{system}" not in means:
            raise ValueError(f"No results for {system}, {dataset}")
if set(rerank) != set(models):
    raise ValueError("Missing reranking results. Run src/analyze.py.")
values = {"means": means, "rerank": rerank}
(root / "paper/values.json").write_text(
    json.dumps(values, indent=2) + "\n", encoding="utf8"
)
try:
    pdf = typst.compile(
        str(root / "paper/main.typ"),
        root=str(root),
        font_paths=[str(root / "paper/fonts")],
    )
except typst.TypstError as e:
    print(e.diagnostic)
    raise SystemExit(1)
(root / "BM25_Retrieval_Study.pdf").write_bytes(pdf)
print("Written BM25_Retrieval_Study.pdf")
