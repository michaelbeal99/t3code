"""First-partial latency from re-decoding the growing utterance prefix.

Audio is fed at real speed in 32 ms VAD windows. Once Silero VAD reports
speech, a background thread re-decodes audio from (onset - 300 ms) to "now"
with the offline transducer every TICK_MS. A tick is skipped while the previous
decode is still running. A word is shown once two consecutive hypotheses agree
on it and it is not the last word of the newer one (LocalAgreement-2), so
fillers hallucinated from a fraction of a word never reach the screen.

    python prefix_partial.py MODEL_DIR VAD_ONNX CORPUS_DIR [TICK_MS] [THREADS] > out.jsonl

Writes audio_sha256, partial_ms and first_text (confirmed), tentative_ms and
tentative_text (first non-filler word), and decodes. Times are from recording start.
Pair it with onset_score.py-style onset times. References are never read.
"""
import hashlib
import json
import re
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

RATE = 16000
PRE = RATE * 300 // 1000
HORIZON_S = 3.0  # stop after this long past onset; later words are pass-2's job


# Backchannel tokens the model emits for a fraction of a word. They never
# start a tentative partial; LocalAgreement still decides what is confirmed.
FILLERS = {"mm", "hmm", "mhm", "uh", "um", "huh", "yeah", "okay", "alright", "no", "oh"}


def words(text):
    return re.findall(r"\w+(?:['’]\w+)*", text.casefold())


def main(model, vad_path, corpus, tick_ms=120, threads=2):
    model, corpus, tick = Path(model), Path(corpus), int(tick_ms) / 1000
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model / "encoder.int8.onnx"), decoder=str(model / "decoder.int8.onnx"),
        joiner=str(model / "joiner.int8.onnx"), tokens=str(model / "tokens.txt"),
        model_type="nemo_transducer", num_threads=int(threads))

    def decode(x):
        s = rec.create_stream()
        s.accept_waveform(RATE, x)
        rec.decode_stream(s)
        return s.result.text.strip()

    decode(np.zeros(RATE // 2, np.float32))  # warm-up
    for path in sorted(corpus.glob("*.wav"), key=lambda p: int(p.stem)):
        data = path.read_bytes()
        with wave.open(str(path)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(vad_path)
        config.silero_vad.min_speech_duration = 0.1
        config.sample_rate = RATE
        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=120)
        win = config.silero_vad.window_size
        state = dict(received=0, onset=None, first=None, text=None, busy=False, decodes=0,
                     prev=None, tentative=None, tentative_text=None)
        lock = threading.Lock()
        start = time.perf_counter()

        def run(upto):
            text = decode(pcm[max(0, state["onset"] - PRE):upto])
            with lock:
                state["decodes"] += 1
                state["busy"] = False
                hyp = [w for w in words(text) if w not in FILLERS]
                prev, state["prev"] = state["prev"], hyp
                if state["tentative"] is None and hyp:
                    state["tentative"] = (time.perf_counter() - start) * 1000
                    state["tentative_text"] = hyp[0]
                if state["first"] is None and prev and len(hyp) >= 2 and prev[0] == hyp[0]:
                    state["first"] = (time.perf_counter() - start) * 1000
                    state["text"] = hyp[0]

        next_tick = None
        workers = []
        for i in range(0, len(pcm), win):
            due = start + (i + win) / RATE
            if (d := due - time.perf_counter()) > 0:
                time.sleep(d)
            vad.accept_waveform(pcm[i:i + win])
            state["received"] = min(len(pcm), i + win)
            if state["onset"] is None and vad.is_speech_detected():
                # The detector fires a few windows after the speech starts.
                state["onset"] = max(0, i + win - 4 * win)
                next_tick = time.perf_counter()
            if state["onset"] is None or state["first"] is not None:
                continue
            if (state["received"] - state["onset"]) / RATE > HORIZON_S:
                break
            now = time.perf_counter()
            with lock:
                ready = not state["busy"] and now >= next_tick
                if ready:
                    state["busy"] = True
            if ready:
                next_tick = now + tick
                t = threading.Thread(target=run, args=(state["received"],))
                t.start()
                workers.append(t)
        for t in workers:
            t.join()
        print(json.dumps(dict(audio_sha256=hashlib.sha256(data).hexdigest(),
                              partial_ms=state["first"], first_text=state["text"],
                              tentative_ms=state["tentative"],
                              tentative_text=state["tentative_text"],
                              decodes=state["decodes"])), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
