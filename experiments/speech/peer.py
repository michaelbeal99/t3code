"""Run a speech worker on loopback. Use SSH forwarding between trusted machines."""
import hmac
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from stream import synthesize


class Worker(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/speech" or not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.authorization
        ):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2000:
                return self.send_error(413)
            text = self.rfile.read(size).decode()
            if not text.strip() or len(text) > 500:
                return self.send_error(400)
            audio = synthesize(text)
        except ValueError:
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(audio)))
        self.end_headers()
        self.wfile.write(audio)


if __name__ == "__main__":
    from stream import authorization
    with HTTPServer(("127.0.0.1", int(os.getenv("SPEECH_PORT", "9761"))), Worker) as server:
        server.authorization = authorization().encode()
        server.serve_forever()
