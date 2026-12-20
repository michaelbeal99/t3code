# Two-pass recognition: Vosk partials + Parakeet finals

Keep the streaming Vosk decoder for live partials, and send each closed speech segment to an offline [Parakeet-TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) transducer (sherpa-onnx int8 export) on a background thread while audio keeps arriving. A Silero VAD closes segments at 300 ms pauses or at a 6 s cap. Each segment is widened from the raw audio by 300 ms before and 200 ms after, never overlapping the previous segment. Non-speech audio is never decoded. Only the tail segment is still pending when the speaker stops.

Lenovo 82SB (Ryzen 5 6600H), cores 0–1 under `guard.py` (nice 12, 85 °C cutoff), 2 ONNX threads, greedy decoding, warm model. Replays run at real speaking speed. `final_ms` is wall time from the last input frame to the joined text. Partial timing is reused from the archived Vosk run.

| Set                                         | Words | Vosk streaming edits (WER) | Two-pass edits (WER) | Error reduction | Vosk final median | Two-pass final median / p95 | Peak °C |
| ------------------------------------------- | ----: | -------------------------: | -------------------: | --------------: | ----------------: | --------------------------: | ------: |
| human1 (LibriSpeech dev-clean, real speech) |   169 |                 34 (20.1%) |             4 (2.4%) |            8.5× |             16 ms |                379 / 574 ms |    65.5 |
| dev1 (synthetic developer terms)            |    35 |                  9 (25.7%) |             3 (8.6%) |              3× |             35 ms |                291 / 324 ms |    62.1 |
| run2 (synthetic smoke)                      |    20 |                  2 (10.0%) |             1 (5.0%) |              2× |             37 ms |                269 / 331 ms |    64.6 |

The developer identifiers went from 4/4 wrong to 1/4 wrong. GitHub, TypeScript and WebSocket came out correct with no glossary. GitLab was heard as "Chitlab" on robotic flite audio.

## How we got here (human1)

| Variant                                     | Edits | Final median / p95 ms |
| ------------------------------------------- | ----: | --------------------: |
| Parakeet, whole utterance after speech ends |     4 |           1178 / 3875 |
| Energy-gated segments while speaking        |    19 |             449 / 639 |
| Silero VAD segments, no padding             |     8 |            476 / 1183 |
| + 300/200 ms padding, 15 s cap              |     4 |            533 / 1210 |
| + 6 s cap                                   | **4** |         **379 / 574** |
| 4 s cap                                     |     5 |             327 / 477 |
| 200 ms pause, 15 s cap                      |     5 |            353 / 1205 |

The energy gate's errors were hallucinated fillers ("Mm-hmm", "Okay") on silence-only segments and a forced cut mid-word. VAD without padding clipped onsets ("Open" and "with" were lost).

## Against the targets

- **Accuracy:** 8.5× fewer errors on real read speech, not 100×. The 4 residual edits on human1 are matter→manner, "at em"→Adam (2 edits) and Birket→Burkitt. The whole-utterance decode makes exactly the same ones, so segmentation adds no errors.
- **Speed:** Compared with the same accuracy decoded after speech ends, the median wait falls 3.1× (1178 → 379 ms) and p95 6.8×, which beats the 2× target. Compared with Vosk-only streaming, the final arrives about 350 ms later, in exchange for 8.5× fewer errors.
- **First partial** is unchanged (Vosk, 760–1180 ms). The <250 ms target is still open.

## Caveats

Six LibriSpeech utterances from one speaker and ten synthetic clips. No noisy audio, no live microphone and no UI or transport are covered. LibriSpeech dev-clean is held out from LibriSpeech training, but Parakeet v2's broader training mix is not fully disclosed. Peak RSS was 840 MiB for the int8 model, which matters on 6 GB machines.

## Distributed angle

The pass-2 decoder is the natural thing to run on a second machine: the Lenovo streams partials and the peer decodes closed segments. Segments are independent, so two peers can decode alternate segments. The tail segment bounds the final wait, so a faster peer shortens it directly. This is not measured yet (the Dell was offline).

## Reproduction

```bash
cd ~/.cache/t3-stt   # holds the corpora, guard.py, sherpa-env (sherpa-onnx 2.0.4)
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
tar xjf sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
S=/path/to/experiments/speech
export OPENBLAS_NUM_THREADS=1 MAX_SEG_MS=6000
python3 guard.py sherpa-env/bin/python $S/two_pass_rt.py sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 human1 2 300 > human1/rt.jsonl
sed -i '/^CPU peak/d' human1/rt.jsonl
python3 $S/score_stt.py human1/refs.jsonl human1/live.jsonl human1/rt.jsonl
```

`two_pass.py` gives the whole-utterance baseline. Model SHA-256 values are encoder `92a10bd9…`, decoder `4d097bae…`, joiner `77a29f3e…` and silero_vad `9e2449e1…`.
