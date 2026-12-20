"""Score saved predictive replay logs separately from decoding."""
import argparse
import json
from pathlib import Path
from statistics import median

from score_stt import distance, load, words


def read_run(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith("CPU peak "):
            continue
        row = json.loads(line)
        key = row["audio_sha256"]
        if key in rows:
            raise ValueError(f"duplicate recording in {path}")
        rows[key] = row
    return rows


def score(refs, runs, baseline):
    if refs.keys() != runs.keys() or refs.keys() != baseline.keys():
        raise ValueError("recording digests must match")
    edits = total = false = neutral = substitutions = offers = 0
    timings = []
    for key, ref in refs.items():
        row = runs[key]
        target = words(ref["intended"])
        tokens = row["text"].split()
        errors = distance(target, words(row["text"]))
        edits += errors
        total += len(target)
        offers += len(row["offers"])
        reverted = tokens.copy()
        for event in reversed(row["events"]):
            start = event["start"]
            if tokens[start] != event["term"]:
                raise ValueError("event does not match transcript")
            reverted[start:start + 1] = event["raw"]
            local_revert = tokens[:start] + event["raw"] + tokens[start + 1:]
            change = errors - distance(target, words(" ".join(local_revert)))
            false += change > 0
            neutral += change == 0
            substitutions += 1
            timings.append({key: event[key] for key in
                            ("proposed_ms", "onset_ms", "support_ms", "decided_ms")})
        if " ".join(reverted) != baseline[key]["text"]:
            raise ValueError("undoing events must reproduce raw transcript")
    cpu = sum(row["cpu_ms"] for row in runs.values())
    raw_cpu = sum(row["cpu_ms"] for row in baseline.values())
    return dict(words=total, edits=edits, wer=edits / total, offers=offers,
                substitutions=substitutions, false_substitutions=false, neutral=neutral,
                cpu_ms=round(cpu), cpu_delta_ms=round(cpu - raw_cpu),
                wall_ms=round(sum(row["wall_ms"] for row in runs.values())),
                median_support_ms=median(t["support_ms"] for t in timings) if timings else None,
                timings=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=load)
    parser.add_argument("logs", type=Path)
    parser.add_argument("corpus")
    args = parser.parse_args()
    modes = ("raw", "glossary", "prediction", "wrong")
    runs = {mode: read_run(args.logs / f"{args.corpus}-{mode}.log") for mode in modes}
    print(json.dumps({mode: score(args.references, run, runs["raw"])
                      for mode, run in runs.items()}, indent=2))
