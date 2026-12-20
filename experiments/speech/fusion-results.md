# Offline keyword fusion

The gate was fixed before scoring. Accept one isolated multiword keyword event at confidence ≥0.95 only if the glossary left the transcript unchanged, raw token timing agrees within 100 ms at both ends, and at most one token differs. Require a unique aligned span. Labels enter only at scoring time.

| Development set | Words | Raw edits | Glossary edits | Fused edits | Missing identifiers after fusion | Extra decoder CPU incl keyword setup |
| --------------- | ----: | --------: | -------------: | ----------: | -------------------------------: | -----------------------------------: |
| dev1            |    35 |         9 |              3 |           1 |                              0/4 |                                9.16% |
| run2            |    20 |         2 |              2 |           2 |                              n/a |                                8.96% |
| near1           |    45 |        18 |             16 |          16 |                              1/3 |                                9.49% |
| human1          |   169 |        34 |             34 |          34 |                              n/a |                               18.65% |

The only incremental edit replaced “jan hub” with GitHub on dev1. The five near-negative cases caught one glossary error inherited by fusion, “Please type script headings in blue” became “please TypeScript headings and blue”. The second synthetic GitHub example remained uncorrected. No human identifier positives. Offline replay excludes UI, machine transport and Python fusion overhead. Peak sampled CPU 71.125°C. Keep experimental.

Use the cached Vosk environment and model in keyword-results.md. Create near1 once with python fusion_cases.py DIR. For each corpus run:

    python keyword_probe.py decode MODEL DIR DIR/events.jsonl
    python fusion.py < DIR/events.jsonl > DIR/fused.jsonl
    python fusion_score.py DIR
