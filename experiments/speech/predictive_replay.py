"""Replay PCM WAVs through causal Vosk vocabulary selection."""
import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import vosk

# General domain cues. An unmatched context produces no proposal.
CUES = {
    "repository": "GitHub", "pull request": "GitHub", "pull request on": "GitHub", "merge request": "GitLab",
    "typed": "TypeScript",
    "browser": "JavaScript", "script in": "Python", "database": "PostgreSQL",
    "component": "React", "container": "Docker", "build": "Docker", "runtime": "Node.js",
    "cluster": "Kubernetes",
}
ALIASES = {
    "GitHub": ("git hub",), "GitLab": ("git lab",),
    "WebSocket": ("web socket",), "TypeScript": ("type script",),
    "JavaScript": ("java script",), "PostgreSQL": ("postgre sql", "postgres q l"),
    "Node.js": ("node j s", "node js"),
}


def proposals(prefix, vocabulary, mode):
    if mode == "glossary":
        return vocabulary
    context = " " + " ".join(prefix[-3:])
    for cue, term in CUES.items():
        if context.endswith(" " + cue) and term in vocabulary:
            if mode == "wrong":
                term = vocabulary[(vocabulary.index(term) + 1) % len(vocabulary)]
            return (term,)
    return ()


def spans(records, forms):
    tokens = [record["word"] for record in records]
    for term, variants in forms.items():
        for variant in variants:
            for start in range(len(tokens) - len(variant) + 1):
                end = start + len(variant)
                if tokens[start:end] == variant:
                    yield term, start, end, round(records[start]["start"] * 1000)


def replay(model, samples, vocabulary, mode):
    decoder = vosk.KaldiRecognizer(model, 16000)
    decoder.SetWords(True)
    decoder.SetMaxAlternatives(5)
    forms = {term: [form.split() for form in (term.lower(), *ALIASES.get(term, ()))]
             for term in vocabulary}
    committed = []
    output = []
    events = []
    proposed = {}
    offers = []
    stride = 3200
    partial = []

    def finish(result, elapsed):
        alternatives = result.get("alternatives", [])
        if not alternatives:
            return
        top = alternatives[0]
        raw = top.get("text", "").split()
        choice = raw
        for alternative in alternatives if proposed else ():
            tokens = alternative.get("text", "").split()
            for term, start, end, onset in spans(alternative.get("result", []), forms):
                if term not in proposed or onset < proposed[term]:
                    continue
                suffix = tokens[end:]
                raw_end = len(raw) - len(suffix)
                if raw[:start] != tokens[:start] or raw[raw_end:] != suffix:
                    continue
                if not 0 < raw_end - start <= max(2, end - start):
                    continue
                replacement = raw[:start] + [term] + raw[raw_end:]
                if replacement != raw:
                    events.append(dict(term=term, start=len(output) + start,
                                       raw=raw[start:raw_end], proposed_ms=proposed[term],
                                       onset_ms=onset, support_ms=elapsed,
                                       decided_ms=elapsed))
                    choice = replacement
                    break
            if choice != raw:
                break
        output.extend(choice)
        committed.extend(raw)

    wall = time.perf_counter()
    cpu = time.process_time()
    for offset in range(0, len(samples), stride):
        chunk = samples[offset:offset + stride]
        before = offset // 32
        elapsed = (offset + len(chunk)) / 32
        if mode != "raw":
            for term in proposals(committed + partial, vocabulary, mode):
                if term not in proposed:
                    proposed[term] = before
                    offers.append(dict(term=term, proposed_ms=before))
        if decoder.AcceptWaveform(chunk):
            finish(json.loads(decoder.Result()), elapsed)
            partial = []
            proposed.clear()
        else:
            result = json.loads(decoder.PartialResult())
            partial = result.get("partial", "").split()
    finish(json.loads(decoder.FinalResult()), len(samples) / 32)
    return dict(text=" ".join(output), events=events, offers=offers, audio_ms=len(samples) / 32,
                cpu_ms=(time.process_time() - cpu) * 1000,
                wall_ms=(time.perf_counter() - wall) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("mode", choices=("raw", "glossary", "prediction", "wrong"))
    args = parser.parse_args()
    vocabulary = tuple(Path(__file__).with_name("vocabulary.txt").read_text().split())
    vosk.SetLogLevel(-1)
    model = vosk.Model(str(args.model))
    for path in sorted(args.audio.glob("*.wav")):
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError(f"{path} must be mono 16-bit PCM at 16 kHz")
            samples = wav.readframes(wav.getnframes())
        row = replay(model, samples, vocabulary, args.mode)
        print(json.dumps(dict(audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **row)))


if __name__ == "__main__":
    main()
