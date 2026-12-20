# Independent acoustic keyword replay

The Vosk grammar detected GitHub on dev1/0.wav, the only reference identifier absent from the unconstrained five-best. The raw and group glossary transcripts both ended in “jan hub”. The grammar reported “git hub” at final flush, 2170 ms into the clip, with an estimated onset of 1500 ms. It also detected the three terms the glossary already recovered.

| Corpus | Raw WER | Group glossary WER | Canonical IDs, raw / glossary | Keyword hits | Absent five-best hits | False triggers |
| ------ | ------: | -----------------: | ----------------------------: | -----------: | --------------------: | -------------: |
| dev1   |    9/35 |               3/35 |                     0/4 / 3/4 |          4/4 |                   1/1 |              0 |
| run2   |    2/20 |               2/20 |                         0 / 0 |            — |                     — |              0 |
| human1 |  34/169 |             34/169 |                         0 / 0 |            — |                     — |              0 |

The complete trigger log follows. The other 12 clips emitted zero triggers, including all six human1 clips. The keyword decoder produced term events only, so it has no transcript WER.

| Clip       | Term       | Decoded form | Onset (ms) | Emitted (ms) | Stage    | Minimum word confidence |
| ---------- | ---------- | ------------ | ---------: | -----------: | -------- | ----------------------: |
| dev1/0.wav | GitHub     | git hub      |       1500 |         2170 | flush    |                    1.00 |
| dev1/1.wav | TypeScript | type script  |        450 |         2100 | endpoint |                    1.00 |
| dev1/2.wav | WebSocket  | web socket   |        630 |         2100 | endpoint |                    1.00 |
| dev1/4.wav | GitLab     | git lab      |        990 |         1720 | flush    |                    1.00 |

One synthetic recovery and 83.6 seconds of keyword-free speech are development evidence only. The experiment has no promotion decision beyond keeping the probe offline. Human1 contributes six negative clips from one speaker. Partial keyword hypotheses were outside the trigger definition.

## Replay design

Two decoder instances share the cached small English Vosk 0.15 model and receive the same consecutive 100 ms PCM chunks in one loop. The keyword instance receives audio and a fixed grammar built from the entire project vocabulary and its existing aliases, plus `[unk]`. Its own endpoint or stream close commits each exact term-form match, with no confidence threshold or clip-specific settings. Only the separate scoring command reads references, joined by WAV digest. Scoring counts hits by reference term multiplicity within each clip and counts surplus occurrences as false triggers. The baseline applies the existing group glossary's final five-best substitution rule to the unconstrained stream.

The model lexicon cannot encode `gitlab`, `websocket`, `typescript`, `postgre sql`, `postgres q l`, `node.js`, or `kubernetes` as written. The probe drops whole unsupported forms because Vosk can silently drop individual unknown tokens. Existing alternate forms cover all affected terms except Kubernetes, leaving grammar coverage at 10 of 11 terms.

## CPU impact

Process CPU time includes frame handling, result processing, and flush. Model load is shared and excluded. The added decoder's setup cost is reported separately. Replay runs as fast as audio can be processed, using the existing CPU guard. These timings measure incremental compute, with end-to-end live latency outside the experiment.

| Corpus | Audio (s) | Baseline CPU (ms) | Added keyword CPU (ms) | Added setup (ms) | Added decode CPU |
| ------ | --------: | ----------------: | ---------------------: | ---------------: | ---------------: |
| dev1   |    12.760 |            2737.6 |                  241.5 |             1.57 |             8.8% |
| run2   |     7.910 |            1652.3 |                  149.8 |             1.03 |             9.1% |
| human1 |    71.465 |            6867.5 |                 1277.8 |             1.57 |            18.6% |
| Total  |    92.135 |           11257.4 |                 1669.1 |             4.17 |            14.8% |

The keyword decoder used 18.1 ms of CPU per second of audio. Guarded runs peaked at 69.0 °C.

## Reproduce

Run from `experiments/speech`.

```bash
cache=~/.cache/t3-stt
logs=$(mktemp -d)
for corpus in dev1 run2 human1; do
  python3 "$cache/guard.py" "$cache/env/bin/python" keyword_probe.py decode \
    "$cache/vosk-model-small-en-us-0.15" "$cache/$corpus" "$logs/$corpus.jsonl" || exit 1
  python3 "$cache/guard.py" "$cache/env/bin/python" keyword_probe.py score \
    "$cache/$corpus/refs.jsonl" "$logs/$corpus.jsonl" || exit 1
done
```
