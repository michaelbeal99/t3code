# Voice release evidence

Scope snapshot, 2026-12-20. Recheck the [feature catalog](https://wisprflow.ai/features) and [command mode](https://docs.wisprflow.ai/articles/4816967992-how-to-use-command-mode) before release. This is a working inventory. A source path, mock test or synthetic example alone cannot close a row.

| Capability                                | Evidence still required                                                                                                                                                             |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Live captions in T3                       | Real mic to visible first partial under 250 ms median, stable first word, correction churn, cancellation, selection preservation. The fork displays partials for streaming engines. |
| Revisions, punctuation, fillers and lists | Compare literal speech and intended drafts separately. Test false starts, negations, contrast, quoted speech and code. T3 has optional cleanup.                                     |
| Context and vocabulary                    | Check names, acronyms, paths and symbols across projects, including false rewrites and ambiguous homophones. T3 dictionary smoke test only.                                         |
| Personalization                           | Verify learned corrections, editable dictionary, multiline snippets, styles by destination and undo.                                                                                |
| Explicit commands                         | Separate edit, draft, translate and search gestures. Preserve original selection on failure. Dictation never executes spoken instructions.                                          |
| Reach                                     | System-wide input across desktop apps, browsers, mobile and tablet, shortcuts, hands-free mode, offline behavior, device sync, history and deletion.                                |
| Language and acoustics                    | Measure each supported language, code switching, accents, quiet speech and noise. A catalog entry cannot establish coverage of 100+ languages.                                      |
| Teams                                     | Shared dictionaries and snippets, revocation, isolation and usage reporting without transcript exposure.                                                                            |
| Paired inference                          | Compare local, best single device and paired with identical consented audio. Verify failover, stale results, disconnects, costs and privacy.                                        |
| Conversation after STT                    | Natural streamed synthesis, voice consistency, interruption and echo cancellation on physical devices.                                                                              |

## Promotion rules

Freeze models, vocabulary, decoder settings, baseline and human speaker splits before confirmation. Exclude development audio. Compare all arms on identical recordings. Require median end-of-speech to editable text at most half baseline and total intended word edits at most one hundredth baseline on the same run. Report sample counts, missing partials, p95, identifier errors, human correction effort, total compute and speaker-clustered uncertainty. Reject apparent wins with dropped clips, regressed tails or identifiers, or insufficient evidence. Zero baseline errors cannot establish a relative reduction.

Current clips are development diagnostics. The streaming Zipformer configuration from 2fddcaa6 missed 250 ms on every synthetic replay and scored 40% WER on both sets. Keep it out of promotion.

## Human replay

Install duckdb alongside the local Vosk environment. Download the [pinned LibriSpeech slice](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet) outside the repository. The script checks the file digest. It contains one speaker and cannot validate generalization.

    OPENBLAS_NUM_THREADS=1 python human_replay.py MODEL_DIR INPUT.parquet /tmp/voice-human --limit 6
    python score_stt.py /tmp/voice-human/{refs,batch,live}.jsonl

First six recordings in ID order, Vosk 0.3.45 small US English 0.15, 20 ms frames. Batch and streaming each made 34 edits over 169 words. Median decoder wait after audio ended was 1093 ms batch and 16 ms streaming. First partial median was 1174 ms from recording start. No network, UI or cleanup included. Peak sampled CPU 73°C with other development work possible.
