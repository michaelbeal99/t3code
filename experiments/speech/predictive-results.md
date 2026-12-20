# Offline predictive streaming ASR

Each mode replays the existing local `dev1` and `run2` WAVs in 100 ms frames through Vosk small English 0.15. Each uses the same unconstrained five-best decoder. Raw takes its first transcript. Glossary offers every entry in `vocabulary.txt` from the beginning of each decoder segment. Prediction uses hand-written cue suffixes over the previous unconstrained partial and committed raw words. The wrong-context control uses the same trigger and shifts its term by one in vocabulary order. Offers persist until the segment closes. This is a small development experiment with hand-authored cues and spoken forms and needs independent data to assess generalization.

A rewrite requires a timed vocabulary form in an unconstrained alternative, an estimated onset at or after the offer, and exact surrounding token agreement with the first transcript. The replaced span must be nonempty and bounded. The first qualifying rewrite wins per segment. Vosk remains free to recognize any word. First support is the audio consumed when the qualifying timed alternative becomes observable at an endpoint or final flush. Onset is Vosk's retrospective timestamp. Untimed partials drive prediction only. No hypothesis is surfaced before support.

The scorer reads references only after decoding and pairs recordings by SHA-256. WER is pooled word edit distance divided by reference words. A false substitution is a rewrite whose individual reversal reduces edit distance. A neutral substitution leaves distance unchanged. These counts measure transcript impact and do not establish whether the model's acoustic evidence was correct. CPU and wall times sum the frame loops and final flushes and exclude model and recognizer setup. These are single-pass measurements from unpaced replay.

## Results

| Corpus | Mode          | Offers | Rewrites | False substitutions |          WER | Wall ms | CPU ms | CPU delta vs. raw |
| ------ | ------------- | -----: | -------: | ------------------: | -----------: | ------: | -----: | ----------------: |
| dev1   | Raw           |      0 |        0 |                   0 | 25.7% (9/35) |    2629 |   2626 |                 0 |
| dev1   | Glossary      |     66 |        3 |                   0 |  8.6% (3/35) |    2657 |   2656 |               +30 |
| dev1   | Prediction    |      2 |        0 |                   0 | 25.7% (9/35) |    2617 |   2616 |               −10 |
| dev1   | Wrong context |      2 |        0 |                   0 | 25.7% (9/35) |    2613 |   2610 |               −16 |
| run2   | Raw           |      0 |        0 |                   0 | 10.0% (2/20) |    1677 |   1676 |                 0 |
| run2   | Glossary      |     44 |        0 |                   0 | 10.0% (2/20) |    1635 |   1633 |               −43 |
| run2   | Prediction    |      1 |        0 |                   0 | 10.0% (2/20) |    1687 |   1684 |                +8 |
| run2   | Wrong context |      1 |        0 |                   0 | 10.0% (2/20) |    1670 |   1670 |                −5 |

First timed acoustic support for the three accepted glossary edits appeared at 1720, 2225, and 2455 ms of audio, with a median of 2225 ms. Those edits were committed at those same times. No prediction or wrong-context offer passed the gate, so neither arm has a measured first-support time or evidence of lower latency. Small CPU deltas fluctuate in both directions. The 10 clips and three contextual offers per control arm give limited coverage of false substitutions. Peak CPU temperature was 71.125 °C across the guarded runs.

## Reproduce

Run from `experiments/speech`.

```bash
cache=~/.cache/t3-stt
logs=$(mktemp -d)
for corpus in dev1 run2; do
  for mode in raw glossary prediction wrong; do
    python3 "$cache/guard.py" "$cache/env/bin/python" predictive_replay.py \
      "$cache/vosk-model-small-en-us-0.15" "$cache/$corpus" "$mode" \
      > "$logs/$corpus-$mode.log" || exit 1
  done
  python3 "$cache/guard.py" "$cache/env/bin/python" predictive_score.py \
    "$cache/$corpus/refs.jsonl" "$logs" "$corpus" || exit 1
done
```
