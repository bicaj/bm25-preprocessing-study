"""Encode all candidate documents for the selected questions with the specified encoder.
Do not pre-select a shortlist of candidates lexically.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from corpora import blocks
from shared import row, save
from tokenizers import Tokenizer


class Encoder:
    def __init__(self, name, folder, threads):
        self.name = name
        self.folder = Path(folder) / name
        self.tok = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=256 if name == "mini" else 512)
        if name == "stella":
            import onnxruntime as ort

            opt = ort.SessionOptions()
            opt.intra_op_num_threads = threads
            opt.inter_op_num_threads = 1
            opt.enable_cpu_mem_arena = False
            self.session = ort.InferenceSession(
                str(self.folder / "onnx/model_quantized.onnx"),
                sess_options=opt,
                providers=["CPUExecutionProvider"],
            )
            assert self.session.get_outputs()[0].name == "sentence_embedding"
            assert self.tok.encode("test").ids[-1] == 151643
        else:
            import torch
            from transformers import AutoModel

            torch.set_num_threads(threads)
            self.net = AutoModel.from_pretrained(
                self.folder, local_files_only=True, weights_only=True
            ).eval()

    def encode(self, texts):
        # Batch inputs of similar token lengths. Encode each distinct string once per call.
        unique = list(dict.fromkeys(texts))
        tokens = [x.ids for x in self.tok.encode_batch(unique)]
        order = sorted(range(len(tokens)), key=lambda j: len(tokens[j]))
        vectors = {}
        cursor = 0
        while cursor < len(order):
            end = cursor + 1
            while (
                end < len(order)
                and end - cursor < 64
                and (end - cursor + 1) * len(tokens[order[end]])
                <= (1536 if self.name == "stella" else 3072)
            ):
                end += 1
            ix = order[cursor:end]
            width = len(tokens[ix[-1]])
            pad = 151643 if self.name == "stella" else 0
            ids = np.full((len(ix), width), pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for k, j in enumerate(ix):
                n = len(tokens[j])
                start = width - n if self.name == "stella" else 0
                ids[k, start : start + n] = tokens[j]
                mask[k, start : start + n] = 1
            if self.name == "stella":
                # ONNX model includes final pooling layer and projection to 1024 dimensions.
                x = self.session.run(
                    ["sentence_embedding"], {"input_ids": ids, "attention_mask": mask}
                )[0]
                assert x.shape == (len(ix), 1024)
            else:
                import torch

                with torch.inference_mode():
                    m = torch.from_numpy(mask)
                    hidden = self.net(
                        input_ids=torch.from_numpy(ids), attention_mask=m
                    ).last_hidden_state
                    x = ((hidden * m[:, :, None]).sum(1) / m.sum(1)[:, None]).numpy()
            if self.name != "contriever":
                x = x / np.linalg.norm(x, axis=1, keepdims=True)
            if not np.isfinite(x).all():
                raise ValueError("At least one component of the encoding is not finite.")
            vectors.update({unique[j]: v.copy() for j, v in zip(ix, x)})
            cursor = end
        return np.stack([vectors[t] for t in texts])


def run(a):
    enc = Encoder(a.model, a.models, a.threads)
    for spec in a.sets:
        name, unit = spec.split("/")
        start = time.monotonic()
        rows = []
        path = Path(a.output) / f"{name}_{unit}_{a.model}.csv"
        pending = path.with_suffix(".inprogress")
        prior = []
        if a.resume and pending.exists():
            with pending.open(encoding="utf8") as f:
                prior = list(csv.DictReader(f))
        for i, b in enumerate(blocks(a.data, name, unit)):
            if a.limit and i >= a.limit:
                break
            if len(rows) < len(prior):
                saved = prior[len(rows) : len(rows) + len(b.queries)]
                assert [r["qid"] for r in saved] == [q.qid for q in b.queries]
                assert all(
                    r["method"] == a.model
                    and r["dataset"] == name
                    and r["unit"] == unit
                    for r in saved
                )
                rows.extend(saved)
                print(f"Reused {len(saved)} completed questions from {b.key}.", flush=True)
                continue
            docs = enc.encode(b.texts)
            queries = enc.encode([q.text for q in b.queries])
            for q, scores in zip(b.queries, queries @ docs.T):
                ranking = np.argsort(-scores, kind="stable")
                rows.append(row(name, unit, q, a.model, ranking, b.docids))
            print(
                f"Processed {len(rows)} questions so far for {spec} with {a.model} "
                f"through {b.key} in {time.monotonic() - start:.1f} s",
                flush=True,
            )
            save(pending, rows)
        if not rows:
            raise ValueError("No results")
        if pending.exists():
            os.replace(pending, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--models", default="models")
    p.add_argument("--output", default="results/runs")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--model", choices=["contriever", "mini", "stella"], required=True)
    p.add_argument("--sets", nargs="+", default=["gorilla/api", "locomo/turn"])
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue from a partial run with identical inputs and parameters",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="process up to this number of blocks per dataset (for debugging)",
    )
    run(p.parse_args())
