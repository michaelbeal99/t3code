# Ordered speech experiment

Run from this directory with Python 3 and FFmpeg built with libflite.

    python3 stream.py --workers 2 --drop 1 < sample.txt > reply.pcm
    ffplay -f s16le -ar 16000 -ch_layout mono reply.pcm

Send one sentence per line. Input can remain open while the first sentence plays. Output streams in sentence order. Compare one worker, two workers and two workers with a discarded second reply. Check identical PCM hashes and one retry in the last run. Stall time assumes playback starts immediately after the first write and ignores device buffering.

This standalone test includes FFmpeg process startup per sentence. It measures same-host scheduling and replay only. No T3 traffic, microphone input or remote peers are involved.

## Next experiment

Use T3's local synthesis worker with the same model, speaker and sample rate on explicitly paired devices. Keep the first sentence local. Give idle workers the next unclaimed sentence within a bounded playback window. On timeout reassign locally, discard duplicate and cancelled results and stop dispatch on cancellation. Never send private text or audio to unapproved peers.

Compare local, best single device, and paired runs on identical replies with cold and warm models. Measure time to first audible sample, playback gaps, total device time, bytes and cancellation latency. A useful result reduces playback stalls or expands usable capacity without a perceptible first-audio regression. Faster completion alone is insufficient.

For dictation, keep live partials local and test remote correction of completed utterances. Measure word error rate, code identifier errors, and finalization delay on consented recordings.

## Paired worker

Run `python3 verify.py` on Linux to exercise the loopback worker, hold back all text after the first sentence until audio arrives, discard one reply, and repeat with the worker offline. All outputs must match the single-worker PCM exactly.

For a manual loopback demo in Bash, run from this directory with non-sensitive text.

    export SPEECH_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
    python3 peer.py &
    worker=$!
    python3 stream.py --peer 9761 < sample.txt > reply.pcm
    kill "$worker"
    unset SPEECH_KEY

Only the first and subsequent even-indexed sentences are guaranteed to stay local. The worker binds to loopback. For separate machines use a trusted SSH tunnel and matching keys, voices and FFmpeg builds. Do not expose this experimental HTTP endpoint publicly. The key authenticates the client only. The scheduler alternates sentences and falls back locally on transport failure. It has no peer discovery, neural model integration or word-level streaming yet.

## Dictation first

Run `python3 score_stt.py references.jsonl local.jsonl paired.jsonl`. Every row has the same lowercase audio_sha256 key for a given recording. Hash the original WAV. Keep references hidden from recognition and correction.

- References contain duration_ms, intended (the desired editable draft, including self-corrections), and identifiers (an array of exact case-sensitive terms).
- Each output contains text, partial_ms from recording start to first visible nonempty partial (null if none), and final_ms from last input frame to usable corrected draft. Replay at recording speed. Include transport and cleanup. Record empty failures as empty text with the actual timeout. Never drop failed rows.
- Compare the current local path, the strongest single-device streaming configuration, and the paired configuration on identical audio. Separate cold and warm trials. Keep private recordings and logs outside Git.

The two targets are half the median wait and one hundredth the word edits against the intended draft. Track tail latency, missing previews and identifier regressions separately. A zero-error baseline has no measurable relative accuracy improvement. A small smoke test cannot establish a 100-fold gain. Use held-out human speakers, noisy audio, names, paths, negations and spoken revisions before making public claims. Score raw recognition against verbatim speech separately from edited drafts.

### Local recognition smoke test

Install vosk 0.3.45 in a Python virtual environment and extract vosk-model-small-en-us-0.15 from the official Vosk model catalog. Use the FFmpeg build above. Choose a new output directory outside this checkout.

    OPENBLAS_NUM_THREADS=1 python replay_stt.py /path/to/vosk-model-small-en-us-0.15 /tmp/stt-run
    python score_stt.py /tmp/stt-run/{refs,batch,live}.jsonl

Each synthesized clip goes through a new decoder twice with shared loaded weights. Order alternates per clip. Batch waits for the entire recording while live processes 100 ms chunks as they arrive. The final timer includes any backlog. Partial timing measures the first nonempty decoder text before UI rendering. These are four synthetic smoke clips without identifiers, not human dictation or the production T3 engine.

### Developer vocabulary replay

Use the same environment as above, plus Node 26 for the fork's TypeScript corrector.

    OPENBLAS_NUM_THREADS=1 python replay_stt.py /path/to/vosk-model-small-en-us-0.15 /tmp/dev-run --frame-ms 20 --fixtures developer.jsonl
    node correct.mjs vocabulary.txt < /tmp/dev-run/live.jsonl > /tmp/dev-run/corrected.jsonl
    python score_stt.py /tmp/dev-run/{refs,live,corrected}.jsonl

This measures the existing T3 custom-word pass in isolation, with warm model weights and an explicitly supplied project glossary. Correction time includes each synchronous rewrite, excluding startup. First partials are unchanged. The six synthetic examples exercise known vocabulary and two ordinary sentences. They are development data, not evidence of generalization.
