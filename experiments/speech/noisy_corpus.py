"""Build a corpus from the pinned LibriSpeech slice, optionally with seeded
pink noise at a fixed SNR, and replay it through streaming Vosk.

    python noisy_corpus.py VOSK_MODEL PARQUET OUT_DIR --limit 30 [--snr-db 10] [--seed 1]

Writes i.wav, refs.jsonl and live.jsonl (Vosk, 20 ms frames, real time) in the
layout two_pass_rt.py and score_stt.py expect. Without --snr-db the audio is
clean. Noise is 1/f, scaled per utterance against the utterance's own RMS.
"""
import argparse
import hashlib
import json
import subprocess
import wave
from pathlib import Path

import duckdb
import numpy as np
import vosk

from human_replay import REV, SHA  # noqa: F401  (same pinned dataset)
from replay_stt import replay


def pink(n, rng):
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spectrum))
    spectrum[1:] /= np.sqrt(f[1:])
    spectrum[0] = 0
    x = np.fft.irfft(spectrum, n)
    return x / np.sqrt(np.mean(x ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("parquet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=30, choices=range(1, 74))
    parser.add_argument("--snr-db", type=float)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != SHA:
        parser.error("unexpected dataset")
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    vosk.SetLogLevel(-1)
    model = vosk.Model(args.model)
    rows = duckdb.execute("SELECT id, audio.bytes, text FROM read_parquet(?) ORDER BY id LIMIT ?",
                          [str(args.parquet), args.limit]).fetchall()
    for i, (key, audio, text) in enumerate(rows):
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", "16000",
                              "-f", "s16le", "-"], input=audio, capture_output=True, check=True).stdout
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
        if args.snr_db is not None:
            signal_rms = np.sqrt(np.mean(x ** 2))
            x = x + pink(len(x), rng) * signal_rms / 10 ** (args.snr_db / 20)
        pcm = np.clip(np.round(x), -32768, 32767).astype("<i2").tobytes()
        path = args.out / f"{i}.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(pcm)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        result = replay(model, pcm, True, 20)
        with (args.out / "live.jsonl").open("a") as log:
            print(json.dumps(dict(audio_sha256=digest, **result)), file=log)
        with (args.out / "refs.jsonl").open("a") as log:
            print(json.dumps(dict(id=key, audio_sha256=digest, intended=text,
                                  duration_ms=len(pcm) / 32, identifiers=[],
                                  snr_db=args.snr_db)), file=log)
        print(key, flush=True)


if __name__ == "__main__":
    main()
