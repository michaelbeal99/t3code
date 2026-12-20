"""Paired TTS scheduling experiment. Read one sentence per line, emit 16 kHz mono s16le."""
import argparse
import concurrent.futures as futures
import hashlib
import http.client
import os
import queue
import threading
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


def authorization():
    key = os.environ.get("SPEECH_KEY", "")
    if len(key) < 32 or not key.isascii() or not key.isalnum():
        raise ValueError("set SPEECH_KEY to a random 32+ character alphanumeric secret")
    return "Bearer " + key


def remote(text, port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("POST", "/speech", text.encode(), {"Authorization": authorization()})
        response = connection.getresponse()
        size = response.length
        if response.status != 200 or not size or size > 8_000_000 or size % 2:
            raise ConnectionError("invalid speech response")
        return response.read()
    finally:
        connection.close()


def stream(lines, workers, drop, peer=None):
    start = time.monotonic()
    digest = hashlib.sha256()
    retries = count = size = peer_chunks = 0
    first = None
    end = stalls = 0.0
    pending = queue.Queue(maxsize=workers * 2)
    offline = threading.Event()
    if peer:
        authorization()

    def feed(local, other):
        try:
            for index, text in enumerate(line.strip() for line in lines if line.strip()):
                if len(text) > 500:
                    raise ValueError("split sentences longer than 500 characters")
                use_peer = bool(peer and index % 2 and not offline.is_set())
                job = other.submit(remote, text, peer) if use_peer else local.submit(synthesize, text)
                pending.put((text, job, use_peer))
        except Exception as error:
            pending.put(error)
        else:
            pending.put(None)

    # Input can stall indefinitely while a model generates its next sentence.
    with futures.ThreadPoolExecutor(1 if peer else workers) as local, futures.ThreadPoolExecutor(1) as other:
        threading.Thread(target=feed, args=(local, other), daemon=True).start()
        while True:
            item = pending.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            text, job, use_peer = item
            try:
                audio = job.result()
                if count == drop:
                    raise ConnectionError("injected lost reply")
                peer_chunks += int(use_peer)
            except (OSError, http.client.HTTPException, subprocess.SubprocessError, ValueError):
                if use_peer:
                    offline.set()
                retries += 1
                audio = local.submit(synthesize, text).result()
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
    print(json.dumps(dict(workers=workers, peer_chunks=peer_chunks, chunks=count, retries=retries,
                          first_s=first, elapsed_s=time.monotonic()-start,
                          audio_s=size/32000, projected_stall_s=stalls,
                          pcm_sha256=digest.hexdigest())), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--drop", type=int, help="discard one reply by zero-based index")
    parser.add_argument("--peer", type=int, help="loopback worker port; implies two workers")
    args = parser.parse_args()
    stream(sys.stdin, 2 if args.peer else args.workers, args.drop, args.peer)
