"""Paced synthetic smoke test. Output JSONL is compatible with score_stt.py."""
import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import vosk
from stream import synthesize


def replay(model, samples, live):
    decoder = vosk.KaldiRecognizer(model, 16000)
    segments = []
    partial = None
    start = time.monotonic()
    for offset in range(0, len(samples), 3200):
        chunk = samples[offset:offset + 3200]
        end = start + (offset + len(chunk)) / 32000
        time.sleep(max(0, end - time.monotonic()))
        if not live:
            continue
        if decoder.AcceptWaveform(chunk):
            segments.append(json.loads(decoder.Result())["text"])
            text = segments[-1]
        else:
            text = json.loads(decoder.PartialResult())["partial"]
        if text and partial is None:
            partial = (time.monotonic() - start) * 1000
    if not live:
        decoder.AcceptWaveform(samples)
    segments.append(json.loads(decoder.FinalResult())["text"])
    return dict(text=" ".join(filter(None, segments)), partial_ms=partial,
                final_ms=(time.monotonic() - end) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    vosk.SetLogLevel(-1)
    model = vosk.Model(args.model)
    for i, line in enumerate(Path(__file__).with_name("sample.txt").read_text().splitlines()):
        samples = synthesize(line)
        path = args.out / f"{i}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(samples)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        def write(name, row):
            with (args.out / (name + ".jsonl")).open("a") as out:
                print(json.dumps(dict(audio_sha256=digest, **row)), file=out)

        write("refs", dict(intended=line, identifiers=[], duration_ms=len(samples)/32))
        for live in (bool(i % 2), not bool(i % 2)):
            write("live" if live else "batch", replay(model, samples, live))


if __name__ == "__main__":
    main()
