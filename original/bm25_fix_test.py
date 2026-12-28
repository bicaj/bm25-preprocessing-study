"""
Does making various changes to the way the input texts are split into words affect
which system wins?

  python bm25_fix_test.py --data locomo
  python bm25_fix_test.py --data longmemeval_s --contriever
  python bm25_fix_test.py --data longmemeval_m --contriever

All BM25 runs use rank_bm25 with default parameters k1=1.5, b=0.75.
Only the preprocessing of queries and documents varies across BM25 runs.
The functions to build the LongMemEval corpora and compute scores are based on
https://github.com/xiaowu0162/LongMemEval (directory src/retrieval, at 9e0b455)
"""
import argparse, json, os, re, urllib.request
from multiprocessing import Pool

import numpy as np
from rank_bm25 import BM25Okapi
import Stemmer

STEM = Stemmer.Stemmer("english")
# These are the 33 English stop words removed in the full preprocessing step.
STOP = set("a an and are as at be but by for if in into is it no not of on or such "
           "that the their then there these they this to was will with".split())


def words(text):
    return re.findall(r"\w+", text.lower())


VARIANTS = {
    "1 split on spaces (README)": lambda s: s.split(" "),
    "2 + lowercase": lambda s: s.lower().split(),
    "3 + drop punctuation": words,
    "4 + stop words, stemming": lambda s: STEM.stemWords([w for w in words(s) if w not in STOP]),
}
BROKEN, FIXED = list(VARIANTS)[0], list(VARIANTS)[-1]
METRICS = ["ndcg@10", "recall_any@5", "recall_all@5"]

URLS = {
    "locomo": "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
    "longmemeval_s": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
    "longmemeval_m": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json",
}


# ---------- functions to compute scores, as per LongMemEval ----------
def dcg(rel, k):
    rel = np.asarray(rel, dtype=float)[:k]
    return rel[0] + np.sum(rel[1:] / np.log2(np.arange(2, rel.size + 1))) if rel.size else 0.0


def score(ranking, ids, gold):
    rel = [1 if i in gold else 0 for i in ids]
    top5 = {ids[r] for r in ranking[:5]}
    return [dcg([rel[r] for r in ranking[:10]], 10) / dcg(sorted(rel, reverse=True), 10),
            float(any(g in top5 for g in gold)), float(all(g in top5 for g in gold))]


# ---------- Each task contains a group ID, question type, question, texts to search,
# corresponding IDs and a set of relevant IDs. ----------
def download(name):
    path = os.path.join("data", URLS[name].split("/")[-1])
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(path):
        print("downloading", URLS[name])
        urllib.request.urlretrieve(URLS[name], path + ".part")
        os.replace(path + ".part", path)
    return path


def load_locomo(path, unit, text_only):
    names = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
    tasks, dropped = [], 0
    for conv in json.load(open(path, encoding="utf8")):
        texts, ids = [], []
        for key, turns in conv["conversation"].items():
            if not isinstance(turns, list) or not turns:
                continue
            # Unless --text-only is used, each LoCoMo turn has the form Name said, "..."
            lines = [t["text"] if text_only else f'{t["speaker"]} said, "{t["text"]}"' for t in turns]
            if unit == "turn":
                texts += lines
                ids += [t["dia_id"] for t in turns]
            else:
                texts.append("\n".join(lines))
                ids.append(turns[0]["dia_id"].split(":")[0])
        known = set(ids)
        for q in conv["qa"]:
            if q["category"] == 5:  # Omit adversarial questions.
                continue
            gold = set(re.findall(r"D\d+:\d+", " ".join(q.get("evidence", []))))
            if unit == "session":
                gold = {g.split(":")[0] for g in gold}
            if not gold or not gold <= known:  # Missing evidence or an unknown evidence ID.
                dropped += 1
                continue
            tasks.append((conv["sample_id"], names[q["category"]], q["question"], texts, ids, gold))
    print(f"Kept {len(tasks)} questions. Omitted {dropped} with missing or invalid evidence.")
    return tasks


def load_longmemeval(path, unit):
    import ijson  # Read 1 question at a time. The M file is several GB.
    tasks, skipped = [], 0
    for e in ijson.items(open(path, "rb"), "item"):
        has_target = any(t.get("has_answer") for s in e["haystack_sessions"] for t in s if t["role"] == "user")
        if "_abs" in e["question_id"] or not has_target:  # Omit abstentions and questions with no relevant user turn.
            skipped += 1
            continue
        texts, ids = [], []
        for sid, sess in zip(e["haystack_session_ids"], e["haystack_sessions"]):
            user = [(i, t) for i, t in enumerate(sess) if t["role"] == "user"]
            if unit == "session":
                texts.append(" ".join(t["content"] for _, t in user))
                hit = any(t.get("has_answer") for _, t in user)
                ids.append(sid if hit else sid.replace("answer", "noans"))
            else:
                for i, t in user:
                    texts.append(t["content"])
                    tid = f"{sid}_{i + 1}"
                    ids.append(tid if t.get("has_answer") else tid.replace("answer", "noans"))
        gold = {i for i in ids if "answer" in i}
        tasks.append((e["question_id"], e["question_type"], e["question"], texts, ids, gold))
    print(f"Kept {len(tasks)} questions. Omitted {skipped} abstentions or questions with no relevant user turn.")
    return tasks


# ---------- functions to perform searches ----------
def run_bm25(task):
    _, _, q, texts, ids, gold = task
    out = []
    for cut in VARIANTS.values():
        s = BM25Okapi([cut(t) for t in texts]).get_scores(cut(q))
        out.append(score(np.argsort(s)[::-1], ids, gold))
    return out


def run_contriever(tasks):
    """Run Contriever, one of the dense retrieval methods used by LongMemEval.
    Requires PyTorch and transformers.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using Contriever, running on", dev)
    tok = AutoTokenizer.from_pretrained("facebook/contriever")
    model = AutoModel.from_pretrained("facebook/contriever").to(dev).eval()
    cache = {}

    def embed(texts):
        new = sorted({t for t in texts if t not in cache}, key=len)
        for i in range(0, len(new), 128):
            batch = new[i:i + 128]
            x = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            with torch.no_grad():
                h = model(**x)[0]
            m = x["attention_mask"][..., None]
            v = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
            cache.update(zip(batch, v))
        return np.stack([cache[t] for t in texts])

    out = []
    for n, (_, _, q, texts, ids, gold) in enumerate(tasks):
        out.append(score(np.argsort(-(embed(texts) @ embed([q])[0]), kind="stable"), ids, gold))
        if n % 25 == 0:
            print(f"Question {n + 1} of {len(tasks)}", flush=True)
    return np.array(out)


# ---------- functions to compute statistics ----------
def interval(diff, groups, n=10000):
    """95% confidence interval for the mean difference. Resample complete groups of
    questions, as several questions can relate to one conversation.
    """
    names, g = np.unique(groups, return_inverse=True)
    total, count = np.bincount(g, diff), np.bincount(g)
    pick = np.random.default_rng(0).integers(0, len(names), (n, len(names)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def report(res, tasks):
    groups, types = [t[0] for t in tasks], np.array([t[1] for t in tasks])
    labels = {
        "1 split on spaces (README)": "1 split on spaces (as described in README)",
        "2 + lowercase": "2 convert to lower case and split on whitespace",
        "3 + drop punctuation": "3 convert to lower case and extract words",
        "4 + stop words, stemming": "4 as 3, remove stop words and apply English Snowball stemming",
    }
    width = max(len(labels.get(k, k)) for k in res) + 2
    print("\n" + f"{'Method':{width}}" + "".join(f"{m:>14}" for m in METRICS))
    for name, r in res.items():
        print(f"{labels.get(name, name):{width}}" + "".join(f"{x:14.3f}" for x in r.mean(0)))
    out = {"n": len(tasks), "mean": {k: dict(zip(METRICS, v.mean(0).tolist())) for k, v in res.items()}, "gain": {}}
    pairs = [(FIXED, BROKEN)]
    if "Contriever" in res:
        pairs += [("Contriever", BROKEN), (FIXED, "Contriever")]
    for a, b in pairs:
        d = res[a][:, 0] - res[b][:, 0]
        lo, hi = interval(d, groups)
        label_a = a.split()[0]
        label_b = b.split()[0]
        print(f"Gain in nDCG@10, {label_a} minus {label_b} = {d.mean():+.3f} "
              f"(95% CI {lo:+.3f} to {hi:+.3f})")
        out["gain"][f"{a} | {b}"] = [d.mean(), lo, hi]
    print("nDCG@10 by type of question (space -> full)")
    for t in sorted(set(types)):
        m = types == t
        print(f"  {t:28} {m.sum():4} questions  {res[BROKEN][m, 0].mean():.3f} -> {res[FIXED][m, 0].mean():.3f}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=URLS, required=True)
    p.add_argument("--file", help="read from this file instead of downloading")
    p.add_argument("--contriever", action="store_true")
    p.add_argument("--text-only", action="store_true", help="omit the speaker’s name and use only the LoCoMo message text")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()
    path = a.file or download(a.data)
    everything = {}
    for unit in ["turn", "session"]:
        print(f"\n===== {a.data} / {unit} =====")
        tasks = load_locomo(path, unit, a.text_only) if a.data == "locomo" else load_longmemeval(path, unit)
        with Pool(a.workers) as pool:
            r = np.array(list(pool.imap(run_bm25, tasks, chunksize=4)))
        res = {name: r[:, i] for i, name in enumerate(VARIANTS)}
        if a.contriever:
            res["Contriever"] = run_contriever(tasks)
        everything[unit] = report(res, tasks)
    out = f"results_{a.data}{'_textonly' if a.text_only else ''}.json"
    json.dump(everything, open(out, "w"), indent=1)
    print("\nWritten to", out)
