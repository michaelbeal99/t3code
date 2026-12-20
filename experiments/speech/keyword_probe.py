"""Replay two independent Vosk decoders and score committed keyword detections."""
import argparse
import hashlib
import json
import re
import time
import wave
from collections import Counter
from pathlib import Path

import vosk

from early_support import STRIDE, observations
from predictive_replay import ALIASES, spans
from score_stt import distance, load, words


def make_forms():
    vocabulary = Path(__file__).with_name("vocabulary.txt").read_text().split()
    return {term: [form.split() for form in (term.lower(), *ALIASES.get(term, ()))]
            for term in vocabulary}


def replay(model, samples, forms, grammar):
    baseline = vosk.KaldiRecognizer(model, 16000)
    baseline.SetWords(True)
    baseline.SetMaxAlternatives(5)
    started = time.process_time()
    keyword = vosk.KaldiRecognizer(model, 16000, grammar)
    keyword.SetWords(True)
    setup_ms = (time.process_time() - started) * 1000
    raw, glossary, triggers = [], [], []
    timeline = []
    nbest = set()

    def finish_baseline(result):
        alternatives = result.get("alternatives", [])
        top = alternatives[0]["text"].split() if alternatives else []
        raw.extend(top)
        if alternatives:
            timeline.extend(alternatives[0].get("result", []))
        matches = list(observations(top, alternatives, forms))
        nbest.update(match["term"] for match in matches)
        match = next((match for match in matches if match["gate"] == "eligible"), None)
        glossary.extend(top if match is None else
                        top[:match["start"]] + [match["term"]] + top[match["end"]:])

    def finish_keyword(result, elapsed, stage):
        records = result.get("result", [])
        for term, start, end, onset in spans(records, forms):
            triggers.append(dict(term=term, end_ms=round(records[end-1]["end"] * 1000), onset_ms=onset, observed_ms=elapsed,
                                 stage=stage, form=" ".join(r["word"] for r in records[start:end]),
                                 confidence=min(r["conf"] for r in records[start:end])))

    baseline_cpu = keyword_cpu = 0
    for offset in range(0, len(samples), STRIDE):
        chunk = samples[offset:offset + STRIDE]
        elapsed = (offset + len(chunk)) / 32
        started = time.process_time()
        if baseline.AcceptWaveform(chunk):
            finish_baseline(json.loads(baseline.Result()))
        else:
            baseline.PartialResult()
        baseline_cpu += time.process_time() - started

        started = time.process_time()
        if keyword.AcceptWaveform(chunk):
            finish_keyword(json.loads(keyword.Result()), elapsed, "endpoint")
        keyword_cpu += time.process_time() - started

    started = time.process_time()
    finish_baseline(json.loads(baseline.FinalResult()))
    baseline_cpu += time.process_time() - started
    started = time.process_time()
    finish_keyword(json.loads(keyword.FinalResult()), len(samples) / 32, "flush")
    keyword_cpu += time.process_time() - started
    return dict(raw=" ".join(raw), glossary=" ".join(glossary), nbest=sorted(nbest),
                timeline=timeline, triggers=triggers, audio_ms=len(samples) / 32, baseline_ms=baseline_cpu * 1000,
                keyword_ms=keyword_cpu * 1000, setup_ms=setup_ms)


def decode(model_path, audio, output):
    vosk.SetLogLevel(-1)
    model = vosk.Model(str(model_path))
    forms = make_forms()
    phrases = [" ".join(form) for variants in forms.values() for form in variants] + ["[unk]"]
    # Vosk silently drops unknown tokens within phrases. Drop the entire form instead.
    unsupported = [phrase for phrase in phrases
                   if any(model.vosk_model_find_word(token) < 0 for token in phrase.split())]
    if "[unk]" in unsupported:
        raise ValueError("model lacks [unk]")
    grammar = json.dumps([phrase for phrase in phrases if phrase not in unsupported])
    print(f"Grammar: {grammar}; unavailable forms: {unsupported}")
    with output.open("w") as out:
        for path in sorted(audio.glob("*.wav")):
            with wave.open(str(path), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                    raise ValueError(f"{path} must be mono 16-bit PCM at 16 kHz")
                samples = wav.readframes(wav.getnframes())
            row = replay(model, samples, forms, grammar)
            print(json.dumps(dict(clip=path.name, audio_sha256=hashlib.sha256(
                path.read_bytes()).hexdigest(), **row)), file=out)


def score(references, output):
    refs, rows = load(references), load(output)
    if refs.keys() != rows.keys():
        raise ValueError("recording digests must match")
    totals = Counter()
    for digest, row in rows.items():
        ref = refs[digest]
        expected = Counter({term: len(re.findall(r"(?<!\w)" + re.escape(term) + r"(?!\w)",
                                                 ref["intended"]))
                            for term in ref["identifiers"]})
        counts = expected.copy()
        target = words(ref["intended"])
        totals["words"] += len(target)
        for arm in ("raw", "glossary"):
            totals[f"{arm}_edits"] += distance(target, words(row[arm]))
            totals[f"{arm}_canonical"] += sum(min(count, row[arm].split().count(term))
                                              for term, count in expected.items())
        for trigger in row["triggers"]:
            term = trigger["term"]
            if counts[term] > 0:
                counts[term] -= 1
                trigger["label"] = "hit"
                totals["hits"] += 1
                totals["absent_nbest_hits"] += term not in row["nbest"]
            else:
                trigger["label"] = "false"
                totals["false"] += 1
        totals["expected"] += sum(expected.values())
        totals["absent_nbest_expected"] += sum(count for term, count in expected.items()
                                               if term not in row["nbest"])
        for key in ("audio_ms", "baseline_ms", "keyword_ms", "setup_ms"):
            totals[key] += row[key]
        print(json.dumps(dict(**row, expected=expected)))
    print(json.dumps(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    decode_parser = sub.add_parser("decode")
    for name in ("model", "audio", "output"):
        decode_parser.add_argument(name, type=Path)
    score_parser = sub.add_parser("score")
    score_parser.add_argument("references", type=Path)
    score_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "decode":
        decode(args.model, args.audio, args.output)
    else:
        score(args.references, args.output)


if __name__ == "__main__":
    main()
