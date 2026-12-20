"""Score only after decoding, pairing all rows by recording digest."""
import sys
from pathlib import Path
from score_stt import distance, load, words

for directory in map(Path, sys.argv[1:]):
    refs = load(directory / "refs.jsonl")
    runs = load(directory / "fused.jsonl")
    if refs.keys() != runs.keys():
        raise ValueError("unpaired input")
    print(directory.name, sum(len(words(r["intended"])) for r in refs.values()), "words")
    for arm in ("raw", "glossary", "fused"):
        errors = missing = 0
        for key, ref in refs.items():
            row = runs[key]
            errors += distance(words(ref["intended"]), words(row[arm]))
            missing += sum(t not in row[arm].split() for t in ref["identifiers"])
            if arm != "raw" and row[arm] != row["raw"]:
                print(row["clip"], row[arm])
        print(arm, errors, "edits", missing, "missing identifiers")
    print("CPU overhead %", round(100 * sum(r["keyword_ms"] + r["setup_ms"] for r in runs.values())
                                   / sum(r["baseline_ms"] for r in runs.values()), 2))
