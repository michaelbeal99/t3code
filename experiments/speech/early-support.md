# Early vocabulary support in Vosk replay

The three predictive offers from the earlier replay reproduced at the same times. One named an intended identifier. None had a timed match in either the streaming partials or the final five-best alternatives.

| Clip       | Offer  | Offer time | Intended term? | Lead to offered term onset | Failure                                                                  |
| ---------- | ------ | ---------: | -------------- | -------------------------- | ------------------------------------------------------------------------ |
| dev1/0.wav | GitHub |    1600 ms | Yes            | Unmeasurable               | The raw final transcript reads “jan hub”. No timed GitHub form appeared. |
| dev1/4.wav | Docker |    1200 ms | No             | No reference occurrence    | The “build” cue offered Docker on a clip containing GitLab.              |
| run2/0.wav | Docker |     900 ms | No             | No reference occurrence    | The “build” cue fired in “The build finished.”                           |

The raw final timestamp for “jan” is 1500 ms. Using that first word of “jan hub” as an offline proxy places the GitHub offer roughly 100 ms after onset. Vosk never timed a GitHub form, so the missing match is the observed rejection reason and the timing gate remains untested for that offer.

The wrong-context control offered GitLab, Node.js, and Node.js at those same times. All three were incorrect and none had a timed match. The prediction arm made no offer for TypeScript or WebSocket.

## Replay and scoring

The replay feeds 100 ms chunks to two CPU recognizers with the small English 0.15 model. The original unconstrained five-best recognizer supplies raw partials for cue generation and supplies the original final fallback. The second unconstrained recognizer uses `SetPartialWords(True)` and supplies Vosk's actual timed top partial. It returned word records on 13 dev1 frames and 12 run2 frames. The script checks for matching segment boundaries.

Raw displays the first recognizer's output. Group glossary offers the entire existing vocabulary at segment start. Predictive offers use the existing cues over the previous raw partial and committed raw words. Wrong context shifts each predictive term by one entry in vocabulary order. The same timed evidence is available to every arm. A provisional rewrite requires a timed spelling or alias match, an onset at or after the offer, exact surrounding token agreement and a bounded nonempty replacement. At endpoint or final flush, the original five-best gate independently selects the final rewrite or falls back to the raw text. References are opened only by the separate scoring command and joined by WAV digest.

First observed support is audio consumed when a timed form first appears, even if no arm offered the term. First stable correct word is the earliest frame of uninterrupted display of the reference identifier in its canonical spelling through final output. Lead equals estimated onset minus offer time, using the first matching final alternative when available and the first timed partial match otherwise. A decoder timestamp estimates onset. The time at which the decoder emits the timestamp measures availability.

| dev1 identifier | First observed support | First stable correct word, group glossary | Raw, predictive, wrong |
| --------------- | ---------------------: | ----------------------------------------: | ---------------------- |
| GitHub          |                      — |                                         — | —                      |
| TypeScript      |        2455 ms (final) |                                   2455 ms | —                      |
| WebSocket       |      2100 ms (partial) |                                   2100 ms | —                      |
| GitLab          |        1720 ms (final) |                                   1720 ms | —                      |

WebSocket appeared 125 ms before the 2225 ms final flush. It was the only identifier with an earlier stable display. Run2 contained no reference identifiers.

| Corpus | Arm            | Offers | Final edits | False final edits | False preview episodes |    Final WER |
| ------ | -------------- | -----: | ----------: | ----------------: | ---------------------: | -----------: |
| dev1   | Raw            |      0 |           0 |                 0 |                      0 | 25.7% (9/35) |
| dev1   | Group glossary |     66 |           3 |                 0 |                      0 |  8.6% (3/35) |
| dev1   | Predictive     |      2 |           0 |                 0 |                      0 | 25.7% (9/35) |
| dev1   | Wrong context  |      2 |           0 |                 0 |                      0 | 25.7% (9/35) |
| run2   | Raw            |      0 |           0 |                 0 |                      0 | 10.0% (2/20) |
| run2   | Group glossary |     44 |           0 |                 0 |                      0 | 10.0% (2/20) |
| run2   | Predictive     |      1 |           0 |                 0 |                      0 | 10.0% (2/20) |
| run2   | Wrong context  |      1 |           0 |                 0 |                      0 | 10.0% (2/20) |

A final edit is false if reversing it reduces the full-clip word edit distance. A preview episode counts contiguous frames in which reverting the same rewrite reduces edit distance to the best matching reference prefix. These are transcript impact metrics. The ten development clips provide limited coverage, particularly for false previews and incorrect offers that receive acoustic support.

## Reproduce on Lenovo

The guarded replay and scoring runs peaked at 70.875 °C. All four arms reproduced the earlier final transcripts, offers and final edits on both corpora.

Run from `experiments/speech`. Decode logs include time-stamped form observations, the displayed text at each frame, and the final top word timestamps. The scorer emits per-offer diagnostics for predictive and wrong context.

```bash
cache=~/.cache/t3-stt
logs=$(mktemp -d)
for corpus in dev1 run2; do
  python3 "$cache/guard.py" "$cache/env/bin/python" early_support.py decode \
    "$cache/vosk-model-small-en-us-0.15" "$cache/$corpus" > "$logs/$corpus.jsonl" || exit 1
  python3 "$cache/guard.py" "$cache/env/bin/python" early_support.py score \
    "$cache/$corpus/refs.jsonl" "$logs/$corpus.jsonl" || exit 1
done
```
