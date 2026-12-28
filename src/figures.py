"""Generate figures directly from contrasts.csv, produced by src/analyze.py.
No further manipulation or input of data is required.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "svg.fonttype": "path",
        "svg.hashsalt": "bm25",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)
INK = "#162E40"
DIM = "#476172"
LIGHT = "#DAE3E8"
TEAL = "#00756C"
RUST = "#B24726"
SLATE = "#416487"
GHOST = "#F1F6F6"


def show(x, d=3):
    if abs(x) < 0.5 * 10 ** (-d):
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", "−")


def write(fig, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    for f in ["svg", "png", "pdf"]:
        metadata = (
            {"Date": None}
            if f == "svg"
            else {"CreationDate": None}
            if f == "pdf"
            else {}
        )
        fig.savefig(out / f"{stem}.{f}", dpi=220, facecolor="white", metadata=metadata)
    plt.close(fig)


def forest(out, stem, data, xlim, ticks, axis, accent=TEAL, heading="CORPUS"):
    n = len(data)
    fig = plt.figure(figsize=(7.25, 0.31 * n + 0.72))
    height = fig.get_figheight()
    ax = fig.add_axes([0.326, 0.46 / height, 0.375, 0.31 * n / height])
    ax.set_xlim(xlim)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=5, colors=DIM, labelsize=8.3)
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, p: "0" if abs(x) < 1e-8 else f"{x:.2f}".replace("-", "−")
        )
    )
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color=LIGHT, lw=0.7)
    ax.axvline(0, color=DIM, lw=1.0)
    trans = ax.get_yaxis_transform()

    def label(x, y, s, c=INK, ha="left", weight="normal", size=8.8):
        ax.text(
            x,
            y,
            s,
            transform=trans,
            ha=ha,
            va="center",
            color=c,
            weight=weight,
            fontsize=size,
            clip_on=False,
        )

    label(-0.857, n - 0.12, heading, DIM, weight="bold", size=7.5)
    label(1.095, n - 0.12, "GAIN", DIM, weight="bold", size=7.5)
    label(1.76, n - 0.12, "95% CI", DIM, "right", "bold", 7.5)
    for j, (title, r) in enumerate(data):
        y = n - j - 1
        m, lo, hi = [float(r[k]) for k in ("delta", "low", "high")]
        c = accent if lo > 0 else RUST if hi < 0 else DIM
        if j % 2 == 0:
            ax.fill_between(
                [-0.86, 1.785],
                y - 0.475,
                y + 0.475,
                transform=trans,
                color=GHOST,
                lw=0,
                zorder=-1,
                clip_on=False,
            )
        label(-0.845, y, title, size=8.6)
        ax.plot([lo, hi], [y, y], color=c, lw=1.65, solid_capstyle="round")
        ax.plot([lo, hi], [y, y], "|", markersize=5, color=c, lw=1)
        ax.scatter([m], [y], s=30, c=c, edgecolors="white", linewidths=0.7, zorder=3)
        label(1.214, y, show(m), c, "right", "bold", 8.6)
        label(1.76, y, f"[{show(lo)}, {show(hi)}]", INK, "right", size=8.0)
    ax.set_xlabel(axis, color=DIM, fontsize=8.1, labelpad=4)
    write(fig, out, stem)


def denseplot(out, table):
    labels = [("locomo", "turn", "LoCoMo"), ("gorilla", "api", "Gorilla")]
    models = [
        ("mini", "MiniLM"),
        ("contriever", "Contriever"),
        ("stella", "Stella 1.5B"),
    ]
    records = []
    for ds, u, dsname in labels:
        for m, title in models:
            if (ds, u, "ndcg10", "space", m) in table:
                records.append(
                    (
                        dsname + "  /  " + title,
                        [table[ds, u, "ndcg10", a, m] for a in ("space", "full")],
                    )
                )
    n = len(records)
    fig = plt.figure(figsize=(7.25, 0.445 * n + 0.72))
    h = fig.get_figheight()
    ax = fig.add_axes([0.288, 0.46 / h, 0.47, 0.445 * n / h])
    ax.set_ylim(-0.5, n - 0.5)
    maxx = max(
        max(abs(float(v[t])) for t in ("low", "high"))
        for _, pair in records
        for v in pair
    )
    right = max(0.2, np.ceil(maxx * 10) / 10)
    ax.set_xlim(-right - 0.01, right + 0.01)
    ax.set_xticks(np.arange(-right, right + 0.01, 0.1))
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, p: "0" if abs(x) < 1e-8 else f"{x:.1f}".replace("-", "−")
        )
    )
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(axis="x", color=LIGHT, lw=0.7)
    ax.axvline(0, c=DIM, lw=1)
    ax.tick_params(axis="x", length=0, colors=DIM, labelsize=8.5)
    trans = ax.get_yaxis_transform()

    def text(x, y, s, ha, c, sz=8.5, w="normal"):
        ax.text(
            x,
            y,
            s,
            transform=trans,
            ha=ha,
            va="center",
            color=c,
            fontsize=sz,
            weight=w,
            clip_on=False,
        )

    text(-0.6, n - 0.23, "CORPUS  /  ENCODER", "left", DIM, 7.6, "bold")
    text(1.215, n - 0.23, "SPACE", "right", RUST, 7.6, "bold")
    text(1.49, n - 0.23, "FULL", "right", TEAL, 7.6, "bold")
    for j, (title, pair) in enumerate(records):
        y = n - j - 1
        if j % 2 == 0:
            ax.fill_between(
                [-0.61, 1.51],
                y - 0.49,
                y + 0.49,
                transform=trans,
                color=GHOST,
                lw=0,
                zorder=-1,
                clip_on=False,
            )
        text(-0.59, y, title, "left", INK)
        for r, c, marker, dy, col in zip(
            pair, [RUST, TEAL], ["s", "o"], [0.135, -0.135], [1.215, 1.49]
        ):
            m, lo, hi = [float(r[k]) for k in ("delta", "low", "high")]
            ax.plot([lo, hi], [y + dy] * 2, color=c, lw=1.55, solid_capstyle="round")
            ax.scatter(
                m,
                y + dy,
                c=c,
                s=27,
                marker=marker,
                edgecolors="white",
                linewidths=0.65,
                zorder=3,
            )
            text(col, y, show(m), "right", c, 8.7, "bold")
    ax.set_xlabel(
        "Standard nDCG@10, BM25 minus each encoder", fontsize=8.5, color=DIM, labelpad=4
    )
    write(fig, out, "dense_comparisons")


def draw(root, out):
    with (root / "contrasts.csv").open(encoding="utf8") as f:
        tbl = {
            (r["dataset"], r["unit"], r["metric"], r["left"], r["right"]): r
            for r in csv.DictReader(f)
        }
    order = [
        ("longmemeval_m", "turn", "LongMemEval-M"),
        ("longmemeval_s", "turn", "LongMemEval-S"),
        ("locomo", "turn", "LoCoMo"),
        ("gorilla", "api", "Gorilla"),
        ("scifact", "document", "SciFact"),
        ("nfcorpus", "document", "NFCorpus"),
        ("longbench", "chunk", "LongBench (chunks)"),
    ]
    forest(
        out,
        "corpus_effects",
        [(title, tbl[ds, u, "ndcg10", "full", "space"]) for ds, u, title in order],
        (-0.01, 0.23),
        [0, 0.05, 0.1, 0.15, 0.2],
        "Gain in standard nDCG@10",
    )
    cuts = [
        ("Convert to lower case only", "lower_space", "space"),
        ("Split on runs of whitespace", "lower_ws", "lower_space"),
        ("Extract words (including _)", "words", "lower_ws"),
        ("Apply English Snowball stemmer", "stem", "words"),
        ("Remove stop words", "full", "stem"),
    ]
    forest(
        out,
        "ablation",
        [
            (label, tbl["longmemeval_m", "turn", "lme_ndcg10", a, b])
            for label, a, b in cuts
        ],
        (-0.02, 0.162),
        [0, 0.05, 0.1, 0.15],
        "Gain in LongMemEval nDCG@10 by preprocessing step",
        accent=SLATE,
        heading="MODIFICATION",
    )
    denseplot(out, tbl)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    a = p.parse_args()
    draw(a.results, a.out)
