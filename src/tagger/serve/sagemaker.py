"""SageMaker serverless container: ``GET /ping`` and ``POST /invocations`` on port 8080.

Same service as the Lambda; only the HTTP wrapper differs. Started by ``docker run <image> serve``.
"""

from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tagger.common.config import load_settings
from tagger.serve.app import Service

log = logging.getLogger(__name__)


class Handler(BaseHTTPRequestHandler):
    """Routes the two paths SageMaker calls."""

    service: Service | None = None
    cold = True

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        """Health check."""
        if self.path == "/ping":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        """Tag one film."""
        if self.path != "/invocations":
            self._send(404, {"error": "not found"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            plot = str(body.get("plot", "")).strip()
        except (ValueError, AttributeError):
            self._send(400, {"error": "body must be JSON with title and plot"})
            return
        if not plot:
            self._send(400, {"error": "plot is required"})
            return
        out = Handler.service.tag(str(body.get("title", "")), plot)
        out["cold_start"], Handler.cold = Handler.cold, False
        self._send(200, out)

    def log_message(self, fmt, *args):
        """Access log through logging instead of stderr."""
        log.info(fmt, *args)


def main() -> None:
    """Load the model, then serve."""
    logging.basicConfig(level=logging.INFO)
    Handler.service = Service(load_settings())
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()


if __name__ == "__main__":
    main()
