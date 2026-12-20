"""Measure causal vocabulary support, then score the saved observations offline."""
import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import vosk

from predictive_replay import ALIASES, proposals, spans
from predictive_score import read_run, score
from score_stt import distance, load, words

MODES = ("raw", "glossary", "prediction", "wrong")
STRIDE = 3200  # 100 ms of mono 16-bit PCM at 16 kHz


def observations(raw, alternatives, forms):
    for alternative in alternatives:
        tokens = alternative["text"].split()
        for term, start, end, onset in spans(alternative.get("result", []), forms):
            suffix = tokens[end:]
            raw_end = len(raw) - len(suffix)
            reason = "eligible"
            if raw[:start] != tokens[:start] or raw[raw_end:] != suffix:
                reason = "surrounding mismatch"
            elif not 0 < raw_end - start <= max(2, end - start):
                reason = "unbounded replacement"
            elif raw[start:raw_end] == [term]:
                reason = "already displayed"
            yield dict(term=term, start=start, end=raw_end, onset_ms=onset, gate=reason)


def replay(model, samples, vocabulary):
    decoder = vosk.KaldiRecognizer(model, 16000)
    decoder.SetWords(True)
    decoder.SetMaxAlternatives(5)
    timed = vosk.KaldiRecognizer(model, 16000)
    timed.SetPartialWords(True)
    forms = {term: [form.split() for form in (term.lower(), *ALIASES.get(term, ()))]
             for term in vocabulary}
    runs = {mode: dict(events=[], offers=[], tokens=[], frames=[]) for mode in MODES}
    active = {mode: {} for mode in MODES}
    raw_prefix, partial, evidence = [], [], []
    segment = 0
    timed_frames = 0
    final_words = []

    def observe(raw, alternatives, elapsed, final):
        matches = list(observations(raw, alternatives, forms))
        for match in matches:
            evidence.append(dict(segment=segment, ms=elapsed, final=final, **match))
        for mode, run in runs.items():
            choice = raw
            event = None
            for match in matches:
                term, start, end = match["term"], match["start"], match["end"]
                offer = active[mode].get(term)
                if offer is None or match["onset_ms"] < offer or match["gate"] != "eligible":
                    continue
                choice = raw[:start] + [term] + raw[end:]
                event = dict(term=term, start=len(run["tokens"]) + start, raw=raw[start:end],
                             proposed_ms=offer, onset_ms=match["onset_ms"],
                             support_ms=elapsed, decided_ms=elapsed)
                break
            run["frames"].append(dict(ms=elapsed, segment=segment, final=final,
                                      text=" ".join(run["tokens"] + choice), event=event))
            if final:
                run["tokens"].extend(choice)
                if event:
                    run["events"].append(event)

    def finish(result, elapsed):
        alternatives = result.get("alternatives", [])
        raw = alternatives[0]["text"].split() if alternatives else []
        final_words.append(alternatives[0].get("result", []) if alternatives else [])
        observe(raw, alternatives, elapsed, True)
        raw_prefix.extend(raw)

    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    for offset in range(0, len(samples), STRIDE):
        chunk = samples[offset:offset + STRIDE]
        before = offset / 32
        elapsed = (offset + len(chunk)) / 32
        for mode in MODES[1:]:
            for term in proposals(raw_prefix + partial, vocabulary, mode):
                if term not in active[mode]:
                    active[mode][term] = before
                    runs[mode]["offers"].append(dict(term=term, proposed_ms=before, segment=segment))

        endpoint = decoder.AcceptWaveform(chunk)
        timed_endpoint = timed.AcceptWaveform(chunk)
        if endpoint != timed_endpoint:
            raise RuntimeError("Vosk recognizers disagree on the segment boundary")
        if endpoint:
            finish(json.loads(decoder.Result()), elapsed)
            timed.Result()
            partial = []
            for offers in active.values():
                offers.clear()
            segment += 1
        else:
            partial = json.loads(decoder.PartialResult()).get("partial", "").split()
            result = json.loads(timed.PartialResult())
            records = result.get("partial_result", [])
            timed_frames += bool(records)
            alternatives = [dict(text=result.get("partial", ""), result=records)] if records else []
            observe(partial, alternatives, elapsed, False)
    finish(json.loads(decoder.FinalResult()), len(samples) / 32)
    cpu_ms = (time.process_time() - cpu_start) * 1000
    wall_ms = (time.perf_counter() - wall_start) * 1000
    for run in runs.values():
        run["text"] = " ".join(run.pop("tokens"))
        run.update(cpu_ms=cpu_ms, wall_ms=wall_ms)
    return dict(runs=runs, evidence=evidence, timed_frames=timed_frames, final_words=final_words)


def identifier_visible(text, term):
    # Match the displayed identifier, including its canonical spelling and spacing.
    return term in text.split()


def offer_report(row, reference, mode):
    run = row["runs"][mode]
    for offer in run["offers"]:
        term = offer["term"]
        matches = [item for item in row["evidence"]
                   if item["segment"] == offer["segment"] and item["term"] == term]
        final = [item for item in matches if item["final"]]
        first = next(iter(matches), None)
        onset = (final or matches)[0]["onset_ms"] if matches else None
        lead = onset - offer["proposed_ms"] if onset is not None else None
        gates = sorted({"onset before offer" if item["onset_ms"] < offer["proposed_ms"]
                        else item["gate"] for item in final})
        accepted = any(frame["final"] and frame["segment"] == offer["segment"]
                       and frame["event"] and frame["event"]["term"] == term
                       for frame in run["frames"])
        yield dict(**offer, correct_term=term in reference["identifiers"],
                   onset_ms=onset, lead_ms=lead,
                   first_observed_ms=first["ms"] if first else None,
                   final_gates=gates or ["no timed form in final alternatives"],
                   accepted=accepted)


def prefix_errors(reference, text):
    tokens = words(text)
    return min(distance(reference[:end], tokens) for end in range(len(reference) + 1))


def score_corpus(refs, rows):
    if rows.keys() != refs.keys():
        raise ValueError("recording digests must match")
    baseline = {key: row["runs"]["raw"] for key, row in rows.items()}
    results = {}
    for mode in MODES:
        runs = {key: row["runs"][mode] for key, row in rows.items()}
        summary = score(refs, runs, baseline)
        timings, offers = [], []
        false_episodes = 0
        for key, run in runs.items():
            ref = refs[key]
            target = words(ref["intended"])
            previous = None
            for frame in run["frames"]:
                event = frame["event"]
                edit = None
                if event and not frame["final"]:
                    start, term = event["start"], event["term"]
                    tokens = frame["text"].split()
                    reverted = " ".join(tokens[:start] + event["raw"] + tokens[start + 1:])
                    if prefix_errors(target, reverted) < prefix_errors(target, frame["text"]):
                        edit = (frame["segment"], start, term, tuple(event["raw"]))
                false_episodes += edit is not None and edit != previous
                previous = edit
            for term in ref["identifiers"]:
                matches = [item for item in rows[key]["evidence"] if item["term"] == term]
                stable = None
                for frame in reversed(run["frames"]):
                    if not identifier_visible(frame["text"], term):
                        break
                    stable = frame["ms"]
                timings.append(dict(clip=rows[key]["clip"], term=term,
                                    first_observed_ms=matches[0]["ms"] if matches else None,
                                    stable_correct_ms=stable))
            if mode in ("prediction", "wrong"):
                offers.extend(dict(clip=rows[key]["clip"], **item)
                              for item in offer_report(rows[key], ref, mode))
        results[mode] = dict(edits=summary["edits"], words=summary["words"], wer=summary["wer"],
                             offers=summary["offers"], final_edits=summary["substitutions"],
                             false_final_edits=summary["false_substitutions"],
                             false_preview_episodes=false_episodes,
                             identifiers=timings, offer_details=offers)
    return dict(timed_frames=sum(row["timed_frames"] for row in rows.values()), modes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    decode = commands.add_parser("decode")
    decode.add_argument("model", type=Path)
    decode.add_argument("audio", type=Path)
    scoring = commands.add_parser("score")
    scoring.add_argument("references", type=load)
    scoring.add_argument("log", type=Path)
    args = parser.parse_args()
    if args.command == "score":
        print(json.dumps(score_corpus(args.references, read_run(args.log)), indent=2))
        return
    vocabulary = tuple(Path(__file__).with_name("vocabulary.txt").read_text().split())
    vosk.SetLogLevel(-1)
    model = vosk.Model(str(args.model))
    for path in sorted(args.audio.glob("*.wav")):
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError(f"{path} must be mono 16-bit PCM at 16 kHz")
            samples = wav.readframes(wav.getnframes())
        result = replay(model, samples, vocabulary)
        print(json.dumps(dict(clip=path.name, audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              **result)), flush=True)


if __name__ == "__main__":
    main()
