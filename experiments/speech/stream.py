"""Local TTS scheduling experiment. Read one sentence per line, emit 16 kHz mono s16le."""
import argparse
import concurrent.futures as futures
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def synthesize(sentence):
    # Keep text out of the filter syntax and process arguments.
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "text").write_text(sentence, encoding="utf-8")
        pcm = subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi",
            "-i", "flite=textfile=text:voice=slt", "-ar", "16000",
            "-ac", "1", "-f", "s16le", "pipe:1",
        ], cwd=directory, check=True, timeout=15, stdout=subprocess.PIPE).stdout
    if not pcm or len(pcm) % 2:
        raise ValueError("invalid audio")
    return pcm


def stream(lines, workers, drop):
    start = time.monotonic()
    digest = hashlib.sha256()
    pending = {}
    retries = count = size = 0
    first = None
    end = stalls = 0.0
    source = enumerate(line.strip() for line in lines if line.strip())
    with futures.ThreadPoolExecutor(workers) as pool:
        while True:
            # Bound speculative work even when the next playback slot is slow.
            while len(pending) < workers * 2:
                item = next(source, None)
                if item is None:
                    break
                index, text = item
                if len(text) > 500:
                    raise ValueError("split sentences longer than 500 characters")
                pending[index] = (text, pool.submit(synthesize, text))
            if not pending:
                break
            text, job = pending.pop(count)
            try:
                audio = job.result()
                if count == drop:
                    raise ConnectionError("injected lost reply")
            except (ConnectionError, subprocess.SubprocessError, ValueError):
                retries += 1
                audio = pool.submit(synthesize, text).result()
            sys.stdout.buffer.write(audio)
            sys.stdout.buffer.flush()
            now = time.monotonic() - start
            if first is None:
                first = now
            else:
                stalls += max(0, now - end)
            end = max(end, now) + len(audio) / 32000
            size += len(audio)
            digest.update(audio)
            count += 1
    print(json.dumps(dict(workers=workers, chunks=count, retries=retries,
                          first_s=first, elapsed_s=time.monotonic()-start,
                          audio_s=size/32000, projected_stall_s=stalls,
                          pcm_sha256=digest.hexdigest())), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--drop", type=int, help="discard one reply by zero-based index")
    args = parser.parse_args()
    stream(sys.stdin, args.workers, args.drop)
