"""Paired real-time Vosk replay of the pinned single-speaker LibriSpeech development slice."""
import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path

import duckdb
import vosk

from replay_stt import replay

REV = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SHA = "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("parquet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=73, choices=range(1, 74))
    args = parser.parse_args()
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != SHA:
        parser.error("unexpected dataset")
    args.out.mkdir(parents=True, exist_ok=False)
    vosk.SetLogLevel(-1)
    model = vosk.Model(args.model)
    rows = duckdb.execute("SELECT id, audio.bytes, text FROM read_parquet(?) ORDER BY id LIMIT ?",
                          [str(args.parquet), args.limit]).fetchall()
    for i, (key, audio, text) in enumerate(rows):
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1",
                              "-ar", "16000", "-f", "s16le", "-"],
                             input=audio, capture_output=True, check=True).stdout
        path = args.out / f"{i}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(pcm)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for live in (bool(i % 2), not bool(i % 2)):
            result = replay(model, pcm, live, 20)
            with (args.out / ("live.jsonl" if live else "batch.jsonl")).open("a") as log:
                print(json.dumps(dict(audio_sha256=digest, **result)), file=log)
        with (args.out / "refs.jsonl").open("a") as log:
            print(json.dumps(dict(id=key, audio_sha256=digest, intended=text,
                                  duration_ms=len(pcm)/32, identifiers=[])), file=log)
        print(key, flush=True)


if __name__ == "__main__":
    main()
