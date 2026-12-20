# First-partial latency

The original target was a first visible word under 250 ms. Earlier runs reported 685–1,180 ms, but those numbers were measured from _recording start_. The test clips have 190–600 ms of leading silence, which no recognizer can remove. From here on, latency is measured from **speech onset**: the first Silero VAD speech frame, found with `onset_score.py`.

All runs use the Lenovo, 2 cores under `guard.py` and real-time replay. Medians are milliseconds after onset.

| Approach                                                                |  human1 | dev1 | run2 | Notes                                                                           |
| ----------------------------------------------------------------------- | ------: | ---: | ---: | ------------------------------------------------------------------------------- |
| Vosk small (current)                                                    |     588 |  547 |  535 | 4/6, 5/6 and 4/4 first words right                                              |
| NeMo FastConformer transducer, 80 ms chunks                             |     481 |  625 |  817 | 7 edits on human1 (vs 34), but 15/35 on synthetic dev1                          |
| Nemotron speech streaming 0.6B, 160 ms                                  |     751 |  810 |  824 | Can't keep real time on 2 cores: final wait 1.9 s median, 5 s p95               |
| Parakeet re-decode of the growing prefix every 120 ms, first hypothesis |    ~250 | ~250 | ~250 | Wrong. Mostly hallucinated fillers ("Mm-hmm", "Yeah") from a fraction of a word |
| Same, LocalAgreement-2 confirmed                                        |     657 |  650 |  735 | Correct but slower than Vosk                                                    |
| Same, first non-filler word shown as tentative                          | **407** |  479 |  317 | 4/6, 5/6 and 1/4 right ("there" for "the" on robotic audio)                     |

## Why 250 ms after onset is not reachable

Parakeet's token timestamps put the _end_ of the first word between −40 and 710 ms after the VAD onset. The timestamps have 80 ms resolution and the VAD onset includes padding, so treat these as rough figures. Most first words end 130–260 ms after onset, and a long name ("Linnell's") ends 710 ms after. A recognizer has to hear most of a word before it can name it. It then needs a frame or two of right context, plus decode time. Vosk's lag after the first word ends was 200–620 ms (median ≈430 ms). The prefix re-decode lowers that to roughly 200–300 ms, but only as a tentative guess.

## Proposed redefinition

1. **Visible feedback under 100 ms from onset.** The VAD fires within about 3 windows (≈100 ms), so the UI can show that speech was heard right away. This can be done today.
2. **Tentative first word within about 300 ms of that word's end.** The tentative prefix decode is close (median ≈400 ms after onset on real speech).
3. **Confirmed text** follows from pass 2 (`two-pass-results.md`, final wait ≈380 ms median).

## Reproduction

```bash
cd ~/.cache/t3-stt; S=/path/to/experiments/speech; export OPENBLAS_NUM_THREADS=1
python3 guard.py sherpa-env/bin/python $S/prefix_partial.py \
  sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 silero_vad.onnx human1 120 2 > human1/prefixT.jsonl
# streaming baselines
(cd $S && python3 ~/.cache/t3-stt/guard.py ~/.cache/t3-stt/sherpa-env/bin/python sherpa_replay.py \
  ~/.cache/t3-stt/human1 ~/.cache/t3-stt/human1/fc80.jsonl MODEL/{tokens.txt,encoder.int8.onnx,decoder.int8.onnx,joiner.int8.onnx} --frame-ms 20)
(cd $S && ~/.cache/t3-stt/sherpa-env/bin/python onset_score.py ~/.cache/t3-stt/silero_vad.onnx ~/.cache/t3-stt/human1 ~/.cache/t3-stt/human1/{live,fc80}.jsonl)
```

The models are the sherpa-onnx `asr-models` release assets `sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8` and `sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25`. Sample sizes are small: 16 clips, of which only human1 is real speech.
