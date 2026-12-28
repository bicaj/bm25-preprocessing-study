"""One 'block' comprises one corpus to be searched, plus associated questions.
There may be more than one block per task.
"""

import csv
import io
import itertools
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import ijson


@dataclass
class Query:
    qid: str
    cluster: str
    category: str
    text: str
    gain: dict  # Document ID -> positive relevance grade. Unlisted documents score 0.


@dataclass
class Block:
    key: str
    docids: list
    texts: list
    queries: list


def locomo(path, unit, text_only=False):
    types = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
    for c in json.loads(path.read_text(encoding="utf8")):
        cid = c["sample_id"]
        ids, docs, queries = [], [], []
        for turns in c["conversation"].values():
            if not isinstance(turns, list) or not turns:
                continue
            lines = [
                t["text"] if text_only else f'{t["speaker"]} said, "{t["text"]}"'
                for t in turns
            ]
            if unit == "turn":
                docs.extend(lines)
                ids.extend(t["dia_id"] for t in turns)
            else:
                docs.append("\n".join(lines))
                ids.append(turns[0]["dia_id"].split(":")[0])
        known = set(ids)
        for j, q in enumerate(c["qa"]):
            if q["category"] == 5:
                continue
            gold = set(re.findall(r"D\d+:\d+", " ".join(q.get("evidence", []))))
            if unit == "session":
                gold = {x.split(":")[0] for x in gold}
            if not gold or not gold <= known:
                continue
            queries.append(
                Query(
                    f"{cid}-{j:03}",
                    cid,
                    types[q["category"]],
                    q["question"],
                    dict.fromkeys(sorted(gold), 1),
                )
            )
        yield Block(cid, ids, docs, queries)


def longmem(path, unit):
    with path.open("rb") as f:
        for e in ijson.items(f, "item"):
            qid = e["question_id"]
            if "_abs" in qid:
                continue
            ids, docs, gold = [], [], {}
            seen = set()
            for sid, sess in zip(
                e["haystack_session_ids"], e["haystack_sessions"], strict=True
            ):
                user = [(i, t) for i, t in enumerate(sess, 1) if t["role"] == "user"]
                if unit == "session":
                    sub = [
                        (
                            sid,
                            " ".join(t["content"] for _, t in user),
                            any(t.get("has_answer") for _, t in user),
                        )
                    ]
                else:
                    sub = [
                        (f"{sid}_{i}", t["content"], t.get("has_answer"))
                        for i, t in user
                    ]
                for k, text, hit in sub:
                    docid = k if hit else k.replace("answer", "noans")
                    # Keep duplicate distractors as separate candidates. Give each a unique ID.
                    if docid in seen:
                        assert "answer" not in docid
                        docid += f"~{len(ids)}"
                    seen.add(docid)
                    ids.append(docid)
                    docs.append(text)
                    if "answer" in docid:
                        gold[docid] = 1
            if gold:
                yield Block(
                    qid,
                    ids,
                    docs,
                    [Query(qid, qid, e["question_type"], e["question"], gold)],
                )


def beir(path, name):
    with zipfile.ZipFile(path) as z:

        def read(part):
            with z.open(f"{name}/{part}.jsonl") as f:
                yield from map(json.loads, f)

        docs = {
            x["_id"]: (x.get("title", "") + " " + x["text"]).strip()
            for x in read("corpus")
        }
        gold = {}
        with z.open(f"{name}/qrels/test.tsv") as f:
            for row in csv.DictReader(
                io.TextIOWrapper(f, encoding="utf8"), delimiter="\t"
            ):
                if int(row["score"]) > 0:
                    gold.setdefault(row["query-id"], {})[row["corpus-id"]] = int(
                        row["score"]
                    )
        queries = [
            Query(x["_id"], x["_id"], "test", x["text"], gold[x["_id"]])
            for x in read("queries")
            if x["_id"] in gold
        ]
        assert len(queries) == len(gold)
        yield Block(name, list(docs), list(docs.values()), queries)


def blocks(root, name, unit):
    root = Path(root)
    if name in ("locomo", "locomo_text"):
        yield from locomo(root / "locomo10.json", unit, name == "locomo_text")
    elif name in ("longmemeval_s", "longmemeval_m"):
        yield from longmem(root / (name + "_cleaned.json"), unit)
    elif name in ("scifact", "nfcorpus"):
        yield from beir(root / (name + ".zip"), name)
    elif name == "longbench":
        yield from longbench(root, unit)
    elif name == "gorilla":
        yield from gorilla(root)
    else:
        raise ValueError(name)


def gorilla(root):
    def records(tag):
        with (root / f"torchhub_{tag}.jsonl").open(encoding="utf8") as f:
            return [json.loads(line) for line in f]

    docs = records("api")
    ids = [f"api-{i:03}" for i in range(len(docs))]
    bycall = {d["api_call"]: k for k, d in zip(ids, docs)}
    assert len(docs) == len(bycall) == 94
    oracle = {q["question_id"]: q["text"] for q in records("oracle")}
    queries = []
    for q in records("0_shot"):
        qid = q["question_id"]
        # The oracle record can have an extra '}' after the API description.
        prefix = q["text"] + " \n Use this API documentation for reference:  "
        s = oracle[qid]
        assert s.startswith(prefix)
        d, pos = json.JSONDecoder().raw_decode(s[len(prefix) :])
        assert s[len(prefix) + pos :].strip() in ("", "}")
        target = bycall[d["api_call"]]
        queries.append(Query(str(qid), target, d["domain"], q["text"], {target: 1}))
    assert len(queries) == 186
    yield Block("torchhub", ids, [str(d) for d in docs], queries)


def chunk200(text):
    """Replicate the LongBench function for splitting English text into chunks of about
    200 words. Preserve the original whitespace rules.
    """

    def size(s):
        return len(re.findall(r"[\u4e00-\u9fa5]|[^\W\u4e00-\u9fa5]+", s))

    current = ""
    out = []
    for s in re.split(r"([。？！；\n.!?;]\s*)", text):
        if current and size(current) + size(s) <= 200:
            current += s if s else " "
        else:
            if current:
                out.append(current)
            current = s
    if current:
        out.append(current)
    return out


def longbench(root, unit):
    with (
        zipfile.ZipFile(root / "longbench.zip") as z,
        z.open("data/passage_retrieval_en.jsonl") as f,
    ):
        for e in map(json.loads, f):
            key = e["_id"]
            raw = e["context"]
            hdr = list(re.finditer(r"(?m)^Paragraph (\d+): ", raw))
            labels = [f"Paragraph {h[1]}" for h in hdr]
            assert labels == [f"Paragraph {i}" for i in range(1, 31)]
            assert len(e["answers"]) == 1
            target = labels.index(e["answers"][0])
            offsets = [h.start() for h in hdr] + [len(raw)]
            if unit == "paragraph":
                texts = [raw[a:b].rstrip() for a, b in itertools.pairwise(offsets)]
                ids = labels
                good = {ids[target]: 1}
            elif unit == "chunk":
                # Consider chunks in order, ignoring whitespace. A chunk is relevant if it overlaps
                # the answer paragraph by at least half the length of the shorter text.
                clean = lambda s: re.sub(r"\s+", "", s)
                texts = chunk200(raw)
                assert clean("".join(texts)) == clean(raw)
                left, right = (
                    len(clean(raw[:j])) for j in offsets[target : target + 2]
                )
                ids = [f"chunk-{i:03}" for i in range(len(texts))]
                good = {}
                pos = 0
                for k, t in zip(ids, texts):
                    end = pos + len(clean(t))
                    overlap = max(0, min(end, right) - max(pos, left))
                    if overlap > 0 and 2 * overlap >= min(end - pos, right - left):
                        good[k] = 1
                    pos = end
                assert good
            else:
                raise ValueError(unit)
            yield Block(
                key,
                ids,
                texts,
                [Query(key, key, "passage_retrieval_en", e["input"], good)],
            )
