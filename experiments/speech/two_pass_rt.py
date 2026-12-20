"""Real-time two-pass replay: feed each recording at speaking speed in Silero VAD
windows (32 ms), close a speech segment at each pause, and decode closed
segments with an offline transducer on a background thread while audio keeps
arriving. final_ms is wall time from the last input frame to the joined text.

    python two_pass_rt.py MODEL_DIR CORPUS_DIR [THREADS] [PAUSE_MS] [VAD_ONNX] > out.jsonl

Reads i.wav and refs.jsonl (audio_sha256 only) and, when present, live.jsonl
for the streaming partial_ms. References are never read for recognition.
"""
import hashlib
import os
import json
import queue
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

MAX_SEG_MS = int(os.environ.get("MAX_SEG_MS", 15000))
PRE_MS = int(os.environ.get("PRE_MS", 300))
POST_MS = int(os.environ.get("POST_MS", 200))


def load_wav(path):
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return rate, pcm.astype(np.float32) / 32768


def make(model, threads):
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model / "encoder.int8.onnx"),
        decoder=str(model / "decoder.int8.onnx"),
        joiner=str(model / "joiner.int8.onnx"),
        tokens=str(model / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=threads,
        decoding_method="greedy_search",
    )


def decode(recognizer, rate, pcm):
    s = recognizer.create_stream()
    s.accept_waveform(rate, pcm)
    recognizer.decode_stream(s)
    return s.result.text.strip()


def make_vad(path, pause_ms):
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(path)
    config.silero_vad.min_silence_duration = pause_ms / 1000
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = MAX_SEG_MS / 1000
    config.sample_rate = 16000
    config.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)


def replay(recognizer, vad_path, rate, pcm, pause_ms):
    """Silero VAD closes speech segments at pauses; non-speech audio is never decoded."""
    if rate != 16000:
        raise ValueError("expected 16 kHz audio")
    vad = make_vad(vad_path, pause_ms)
    window = vad.config.silero_vad.window_size
    jobs, texts = queue.Queue(), {}

    def worker():
        while (job := jobs.get()) is not None:
            idx, seg = job
            texts[idx] = decode(recognizer, rate, seg)

    t = threading.Thread(target=worker)
    t.start()
    idx = 0
    taken = 0  # end of the audio already handed to a segment
    received = 0
    pre, post = rate * PRE_MS // 1000, rate * POST_MS // 1000

    def drain():
        # Silero trims onsets and offsets; widen each segment from the raw
        # audio already received, without overlapping the previous segment.
        nonlocal idx, taken
        while not vad.empty():
            seg = vad.front
            begin = max(taken, seg.start - pre)
            stop = min(received, seg.start + len(seg.samples) + post)
            vad.pop()
            if stop <= begin:
                continue
            jobs.put((idx, pcm[begin:stop]))
            idx += 1
            taken = stop

    start = time.perf_counter()
    for i in range(0, len(pcm), window):
        due = start + (i + window) / rate
        if (delay := due - time.perf_counter()) > 0:
            time.sleep(delay)
        vad.accept_waveform(pcm[i:i + window])
        received = min(len(pcm), i + window)
        drain()
    end = time.perf_counter()
    vad.flush()
    drain()
    jobs.put(None)
    t.join()
    text = " ".join(texts[k] for k in range(idx) if texts[k])
    return text, (time.perf_counter() - end) * 1000, idx


def main(model, corpus, threads=2, pause_ms=300, vad="silero_vad.onnx"):
    model, corpus = Path(model), Path(corpus)
    recognizer = make(model, int(threads))
    live = {}
    if (corpus / "live.jsonl").exists():
        for line in (corpus / "live.jsonl").read_text().splitlines():
            row = json.loads(line)
            live[row["audio_sha256"]] = row["partial_ms"]
    keys = [json.loads(l)["audio_sha256"] for l in (corpus / "refs.jsonl").read_text().splitlines()]
    rate, pcm = load_wav(corpus / "0.wav")
    decode(recognizer, rate, pcm)  # warm-up
    for i, key in enumerate(keys):
        path = corpus / f"{i}.wav"
        if hashlib.sha256(path.read_bytes()).hexdigest() != key:
            raise ValueError(f"{path}: digest mismatch")
        rate, pcm = load_wav(path)
        text, final_ms, segments = replay(recognizer, vad, rate, pcm, int(pause_ms))
        print(json.dumps({"audio_sha256": key, "text": text, "partial_ms": live.get(key),
                          "final_ms": final_ms, "segments": segments,
                          "audio_ms": len(pcm) * 1000 / rate}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
