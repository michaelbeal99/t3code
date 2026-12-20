# Ordered speech experiment

Run from this directory with Python 3 and FFmpeg built with libflite.

    python3 stream.py --workers 2 --drop 1 < sample.txt > reply.pcm
    ffplay -f s16le -ar 16000 -ch_layout mono reply.pcm

Use a completed text file with one sentence per line. Input lookahead can block on an open pipe. Output streams in sentence order. Compare one worker, two workers and two workers with a discarded second reply. Check identical PCM hashes and one retry in the last run. Stall time assumes playback starts immediately after the first write and ignores device buffering.

This standalone test includes FFmpeg process startup per sentence. It measures same-host scheduling and replay only. No T3 traffic, microphone input or remote peers are involved.

## Next experiment

Use T3's local synthesis worker with the same model, speaker and sample rate on explicitly paired devices. Keep the first sentence local. Give idle workers the next unclaimed sentence within a bounded playback window. On timeout reassign locally, discard duplicate and cancelled results and stop dispatch on cancellation. Never send private text or audio to unapproved peers.

Compare local, best single device, and paired runs on identical replies with cold and warm models. Measure time to first audible sample, playback gaps, total device time, bytes and cancellation latency. A useful result reduces playback stalls or expands usable capacity without a perceptible first-audio regression. Faster completion alone is insufficient.

For dictation, keep live partials local and test remote correction of completed utterances. Measure word error rate, code identifier errors, and finalization delay on consented recordings.
