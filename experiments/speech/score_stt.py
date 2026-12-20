"""Score paired JSONL dictation replays. See README for timing and reference rules."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median


def load(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["audio_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", key) or key in rows:
            raise ValueError("invalid or duplicate recording digest")
        rows[key] = row
    if not rows:
        raise ValueError("empty replay")
    return rows


def words(text):
    return re.findall(r"\w+(?:['’]\w+)*", text.casefold())


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = current
    return previous[-1]


def timing(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid elapsed milliseconds")
    return value


def score(refs, runs):
    if refs.keys() != runs.keys():
        raise ValueError("recordings must match exactly")
    edits = total = broken = protected = 0
    waits, first = [], []
    for key, ref in refs.items():
        run = runs[key]
        target = words(ref["intended"])
        if not target:
            raise ValueError("empty reference")
        result = run["text"]
        edits += distance(target, words(result))
        total += len(target)
        for term in set(ref["identifiers"]):
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
            expected = len(re.findall(pattern, ref["intended"]))
            if not term or not expected:
                raise ValueError("identifier absent from reference")
            protected += 1
            broken += len(re.findall(pattern, result)) != expected
        wait = timing(run["final_ms"])
        waits.append(wait)
        if run["partial_ms"] is not None:
            partial = timing(run["partial_ms"])
            if partial > timing(ref["duration_ms"]) + wait:
                raise ValueError("partial after final")
            first.append(partial)
    return dict(recordings=len(refs), words=total, edits=edits, intended_wer=edits/total,
                identifier_errors=broken, identifiers=protected, final_median_ms=median(waits),
                final_p95_ms=sorted(waits)[math.ceil(.95*len(waits))-1],
                partial_count=len(first), partial_median_ms=median(first) if first else None)


def compare(refs, baseline, candidate):
    a, b = score(refs, baseline), score(refs, candidate)
    return dict(baseline=a, candidate=b,
                twice_as_fast=a["final_median_ms"] > 0 and
                2*b["final_median_ms"] <= a["final_median_ms"],
                hundredfold_error_reduction=(100*b["edits"] <= a["edits"]
                                             if a["edits"] else None),
                tail_regressed=b["final_p95_ms"] > a["final_p95_ms"],
                identifiers_regressed=b["identifier_errors"] > a["identifier_errors"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("references", "baseline", "candidate"):
        parser.add_argument(name, type=load)
    args = parser.parse_args()
    print(json.dumps(compare(args.references, args.baseline, args.candidate), indent=2))
