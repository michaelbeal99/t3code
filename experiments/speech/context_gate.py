"""Fit a masked-context linear classifier or evaluate its saved weights."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
}


def encoder(root):
    for name, digest in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected file: {name}")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(root / "model_quint8_avx2.onnx"), options,
                                 providers=["CPUExecutionProvider"])

    def encode(context):
        if context.count("{}") != 1:
            raise ValueError("expected one candidate slot")
        tokens = tokenizer.encode(context.replace("{}", "[MASK]"))
        ids = np.asarray([tokens.ids[:sum(tokens.attention_mask)]], dtype=np.int64)
        values = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                  "token_type_ids": np.zeros_like(ids)}
        vector = model.run(None, {i.name: values[i.name] for i in model.get_inputs()})[0][0].mean(0)
        return vector / np.linalg.norm(vector)

    return encode


def fit(x, y):
    centered = x - x.mean(0)
    weights = centered.T @ np.linalg.solve(centered @ centered.T + .1*np.eye(len(y)), y)
    return weights, float(-x.mean(0) @ weights)


def train(rows, encode):
    x = np.stack([encode(r[2]) for r in rows])
    y = np.array([2*int(r[3])-1 for r in rows])
    groups = np.array([r[0] for r in rows])
    held = np.zeros(len(rows))
    for group in sorted(set(groups)):
        mask = groups == group
        w, b = fit(x[~mask], y[~mask])
        held[mask] = x[mask] @ w + b
    # Only edit above the highest out-of-fold negative. Ties preserve input.
    threshold = max(0., float(held[y < 0].max()))
    w, b = fit(x, y)
    return dict(weights=w.tolist(), bias=b, threshold=threshold, terms=sorted(set(groups)),
                veto=min(0., float(held[y > 0].min())),
                encoder=FILES)


def evaluate(rows, encode, artifact):
    if artifact["encoder"] != FILES or set(artifact["terms"]) & {r[0] for r in rows}:
        raise ValueError("encoder mismatch or overlapping vocabulary")
    w = np.array(artifact["weights"])
    scores, times = [], []
    for _, _, context, _ in rows:
        start = time.perf_counter()
        scores.append(float(encode(context) @ w + artifact["bias"]))
        times.append(1000*(time.perf_counter()-start))
    labels = np.array([r[3] == "1" for r in rows])
    print("median_ms", np.median(times), "p95_ms", np.percentile(times, 95))
    for name, threshold in [("direct", 0.), ("conservative", artifact["threshold"]), ("veto", artifact["veto"])]:
        accept = np.array(scores) > threshold
        print(name, "threshold", threshold, "false_edits", sum(accept & ~labels),
              "misses", sum(~accept & labels), "errors_at_rows", (np.flatnonzero(accept != labels)+1).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "test"])
    parser.add_argument("root", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    encode = encoder(args.root)
    filename = "intent.tsv" if args.mode == "train" else "intent_unseen.tsv"
    with Path(__file__).with_name(filename).open() as src:
        rows = list(csv.reader(src, delimiter="\t"))
    if args.mode == "train":
        args.artifact.write_text(json.dumps(train(rows, encode), allow_nan=False))
    else:
        evaluate(rows, encode, json.loads(args.artifact.read_text()))
