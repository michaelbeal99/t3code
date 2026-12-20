"""Evaluate an offline binary vocabulary decision, never execute the transcript."""
import csv
import os
import json
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def choose(url, term, literal, sentence):
    prompt = (f"Is the phrase [{literal}] used as the software name {term} in the "
              "following sentence? Answer Y for the software, N for ordinary speech. "
              "Return just Y or N.\n" + sentence.format("[" + literal + "]"))
    if os.getenv("FEW_SHOT"):
        prompt = ("Classify the bracketed words. Y = a programming language, software library or "
                  "software product. N = ordinary English. Prefer N if ambiguous.\n"
                  "I ate an [apple]. => N\n"
                  "Run the tests in [python]. => Y\n"
                  "The [python] escaped from the zoo. => N\n"
                  "Install [docker] on this machine. => Y\n"
                  "We will [spring] into action. => N\n"
                  + sentence.format("[" + literal + "]") + " =>")
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps({
        "model": "local", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 1, "seed": 17,
    }).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def run(model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(["llama-server", "-m", model, "--host", "127.0.0.1",
                               "--port", str(port), "-ngl", "0", "-t", os.getenv("INTENT_THREADS", "1"),
                               "-np", "1", "-c", "1024"], stdout=sys.stderr)
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise RuntimeError("server failed")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1):
                    break
            except OSError:
                time.sleep(.1)
        else:
            raise TimeoutError("model unavailable")
        rows = list(csv.reader(Path(__file__).with_name("intent.tsv").read_text().splitlines(),
                               delimiter="\t"))
        elapsed, predictions = [], []
        for term, literal, sentence, _ in rows:
            start = time.monotonic()
            answer = choose(url, term, literal, sentence)
            elapsed.append(round((time.monotonic() - start)*1000, 2))
            predictions.append(answer)
        labels = [label == "1" for *_, label in rows]
        accepted = [p == "Y" for p in predictions]
        print(json.dumps(dict(model=Path(model).name, predictions=predictions, ms=elapsed,
            median_ms=statistics.median(elapsed), invalid=sum(p not in ("Y","N") for p in predictions),
            false_edits=sum(a and not b for a,b in zip(accepted, labels)),
            missed=sum(b and not a for a,b in zip(accepted, labels)))))
    finally:
        server.terminate()
        try:
            server.wait(timeout=4)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    for path in sys.argv[1:]:
        run(path)
