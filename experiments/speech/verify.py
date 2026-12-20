"""Exercise real synthesis, incremental input, and peer loss without opening a LAN port."""
import os
import secrets
import select
import subprocess
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

from peer import Worker
from stream import authorization

os.chdir(Path(__file__).parent)
os.environ["SPEECH_KEY"] = secrets.token_hex(32)
source = Path("sample.txt").read_bytes()
cmd = [sys.executable, "stream.py"]
reference = subprocess.check_output(cmd, input=source)
with HTTPServer(("127.0.0.1", 0), Worker) as server:
    server.authorization = authorization().encode()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    paired = cmd + ["--peer", str(server.server_port)]
    with subprocess.Popen(paired, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        first, rest = source.split(b"\n", 1)
        child.stdin.write(first + b"\n")
        child.stdin.flush()
        assert select.select([child.stdout], [], [], 5)[0], "first audio blocked on later input"
        prefix = os.read(child.stdout.fileno(), 2)
        output, _ = child.communicate(rest, timeout=20)
        assert child.returncode == 0 and prefix + output == reference
    assert subprocess.check_output(paired + ["--drop", "1"], input=source) == reference
    server.shutdown()
assert subprocess.check_output(paired, input=source) == reference
