"""Replay 16 kHz mono PCM WAVs through a streaming Sherpa-ONNX transducer."""
import argparse
import hashlib
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

from score_stt import words

SAMPLE_RATE = 16000


def replay(recognizer, samples, frame_ms):
    stream = recognizer.create_stream()
    stride = SAMPLE_RATE * frame_ms // 1000
    first_partial = None
    first_word = None
    stable_since = None
    start = time.monotonic()
    end = start + len(samples) / SAMPLE_RATE

    def decode(*, flushing=False):
        nonlocal first_partial, first_word, stable_since
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
            text = recognizer.get_result(stream).strip()
            elapsed = (time.monotonic() - start) * 1000
            if text and first_partial is None and not flushing:
                first_partial = elapsed
            current = next(iter(words(text)), None)
            if current != first_word:
                first_word = current
                stable_since = elapsed if current else None

    for offset in range(0, len(samples), stride):
        chunk = samples[offset:offset + stride]
        deadline = start + (offset + len(chunk)) / SAMPLE_RATE
        time.sleep(max(0, deadline - time.monotonic()))
        stream.accept_waveform(SAMPLE_RATE, chunk)
        decode()

    # Supply right context at EOF for the last encoder chunk.
    stream.accept_waveform(SAMPLE_RATE, np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    stream.input_finished()
    decode(flushing=True)
    return dict(text=recognizer.get_result(stream).strip(), partial_ms=first_partial,
                stable_first_word_ms=stable_since,
                final_ms=(time.monotonic() - end) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav_dir", "output", "tokens", "encoder", "decoder", "joiner"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--frame-ms", type=int, choices=(20, 40, 100), default=100)
    args = parser.parse_args()
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(args.tokens), encoder=str(args.encoder), decoder=str(args.decoder),
        joiner=str(args.joiner), num_threads=2, sample_rate=SAMPLE_RATE,
        provider="cpu", decoding_method="greedy_search", enable_endpoint_detection=False,
    )
    paths = sorted(args.wav_dir.glob("*.wav"))
    if not paths:
        parser.error("no WAV files found")
    with args.output.open("x", encoding="utf8") as output:
        for path in paths:
            data = path.read_bytes()
            with wave.open(io.BytesIO(data), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
                    raise ValueError(f"{path} must contain 16 kHz mono PCM16")
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            if not samples.size:
                raise ValueError(f"{path} contains no audio")
            result = replay(recognizer, samples.astype(np.float32) / 32768, args.frame_ms)
            print(json.dumps(dict(audio_sha256=hashlib.sha256(data).hexdigest(), **result)),
                  file=output, flush=True)


if __name__ == "__main__":
    main()
