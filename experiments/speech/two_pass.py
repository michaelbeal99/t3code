"""Two-pass replay: keep the archived streaming partials, re-decode each finished
utterance with an offline transducer (e.g. Parakeet-TDT) and report the wait
after the last input frame. See two-pass-results.md.

    python two_pass.py MODEL_DIR CORPUS_DIR > CORPUS_DIR/two_pass.jsonl

CORPUS_DIR holds i.wav, refs.jsonl (only audio_sha256 is read) and live.jsonl
(the streaming run whose partial_ms is reused). References are never read for
recognition.
"""
import hashlib
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx


def load_wav(path):
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need mono 16-bit PCM")
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return rate, pcm.astype(np.float32) / 32768


def main(model, corpus, threads=2):
    model, corpus = Path(model), Path(corpus)
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model / "encoder.int8.onnx"),
        decoder=str(model / "decoder.int8.onnx"),
        joiner=str(model / "joiner.int8.onnx"),
        tokens=str(model / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=threads,
        decoding_method="greedy_search",
    )
    live = {}
    for line in (corpus / "live.jsonl").read_text().splitlines():
        row = json.loads(line)
        live[row["audio_sha256"]] = row
    keys = [json.loads(l)["audio_sha256"] for l in (corpus / "refs.jsonl").read_text().splitlines()]
    # Warm up once so the timings below are warm-model decodes.
    rate, pcm = load_wav(corpus / "0.wav")
    s = recognizer.create_stream()
    s.accept_waveform(rate, pcm)
    recognizer.decode_stream(s)
    for i, key in enumerate(keys):
        path = corpus / f"{i}.wav"
        if hashlib.sha256(path.read_bytes()).hexdigest() != key:
            raise ValueError(f"{path}: digest mismatch")
        rate, pcm = load_wav(path)
        start = time.perf_counter()
        s = recognizer.create_stream()
        s.accept_waveform(rate, pcm)
        recognizer.decode_stream(s)
        text = s.result.text.strip()
        final_ms = (time.perf_counter() - start) * 1000
        print(json.dumps({
            "audio_sha256": key,
            "text": text,
            "partial_ms": live[key]["partial_ms"],
            "final_ms": final_ms,
            "audio_ms": len(pcm) * 1000 / rate,
        }), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3], *(int(x) for x in sys.argv[3:4]))
