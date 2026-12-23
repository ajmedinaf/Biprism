"""The endpoint client over real HTTP on localhost."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from biprism.runner.config import RunnerError
from biprism.runner.endpoint import EndpointGenerator


def test_a_redirect_is_refused_and_the_key_is_not_forwarded(monkeypatch):
    seen = []

    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            seen.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    monkeypatch.setenv("BIPRISM_API_KEY", "test-key")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = EndpointGenerator(f"http://127.0.0.1:{server.server_port}/v1", "m")
        with pytest.raises(RunnerError, match="HTTP 302"):
            backend.greedy(["hola"], 8)
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["/v1/chat/completions"]
