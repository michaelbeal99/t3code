"""Score replays with first-partial latency measured from speech onset.

    python onset_score.py VAD_ONNX CORPUS_DIR RUN.jsonl [RUN.jsonl ...]

Onset is where Silero VAD first detects speech in i.wav (min speech 100 ms).
Leading silence in a recording is not recognizer latency, so partial_ms is
reported as partial_ms - onset. WER and final waits come from score_stt.py.
"""
import hashlib
import json
import sys
import wave
from pathlib import Path
from statistics import median

import numpy as np
import sherpa_onnx

from score_stt import load, score


def onset_ms(vad_path, path):
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(vad_path)
    config.silero_vad.min_speech_duration = 0.1
    config.sample_rate = rate
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=120)
    for i in range(0, len(pcm), 512):
        vad.accept_waveform(pcm[i:i + 512])
    vad.flush()
    if vad.empty():
        raise ValueError(f"{path}: no speech")
    return vad.front.start * 1000 / rate


def main(vad_path, corpus, *runs):
    corpus = Path(corpus)
    refs = load(corpus / "refs.jsonl")
    onsets = {}
    for path in sorted(corpus.glob("*.wav")):
        onsets[hashlib.sha256(path.read_bytes()).hexdigest()] = onset_ms(vad_path, path)
    for run in runs:
        rows = load(run)
        s = score(refs, rows)
        after = [rows[k]["partial_ms"] - onsets[k] for k in refs if rows[k].get("partial_ms") is not None]
        print(json.dumps(dict(run=Path(run).name, edits=s["edits"], words=s["words"],
                              wer=round(s["intended_wer"], 4),
                              identifier_errors=f'{s["identifier_errors"]}/{s["identifiers"]}',
                              partial_after_onset_median_ms=round(median(after)) if after else None,
                              partial_after_onset_max_ms=round(max(after)) if after else None,
                              final_median_ms=round(s["final_median_ms"]),
                              final_p95_ms=round(s["final_p95_ms"]))))


if __name__ == "__main__":
    main(*sys.argv[1:])
