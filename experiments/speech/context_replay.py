"""Gate proposed glossary edits with surrounding raw words, then score separately."""
import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from context_gate import encoder, FILES


def filter_edits(row, encode, artifact):
    raw = row["raw"].split()
    proposed = row["fused"].split()
    accepted = []
    for change, i, j, a, b in SequenceMatcher(None, raw, proposed, autojunk=False).get_opcodes():
        replacement = raw[i:j]
        if change == "replace" and b == a+1:
            context = " ".join(raw[:i] + ["{}"] + raw[j:])
            score = float(encode(context) @ artifact["weights"] + artifact["bias"])
            if score > artifact["threshold"]:
                replacement = proposed[a:b]
        accepted.extend(replacement)
    return " ".join(accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--veto", action="store_true")
    args = parser.parse_args()
    artifact = json.loads(args.artifact.read_text())
    if args.veto:
        artifact["threshold"] = artifact["veto"]
    if artifact["encoder"] != FILES:
        parser.error("incompatible encoder")
    artifact["weights"] = np.asarray(artifact["weights"])
    encode = encoder(args.root)
    with args.input.open() as src:
        for line in src:
            row = json.loads(line)
            row["fused"] = filter_edits(row, encode, artifact)
            print(json.dumps(row))
