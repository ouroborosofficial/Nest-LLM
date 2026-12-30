"""Nest Monitor UI route, versioned assets, and split-port isolation tests."""
from __future__ import annotations

import socket
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from serve.tests.test_server import CTX, ROOT, RecordingEngine  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(port: int, path: str, key: str | None = None) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


class NestMonitorRoute(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(RecordingEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_monitor_page_and_versioned_assets(self):
        code, headers, body = _get(self.port, "/monitor")
        self.assertEqual(code, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn("frame-ancestors", headers["content-security-policy"])
        text = body.decode("utf-8")
        self.assertIn("<title>Nest — Monitor</title>", text)
        self.assertRegex(text, r'"web/nest-monitor\.css\?v=[0-9a-f]{10}"')
        self.assertRegex(text, r'"web/nest-monitor\.js\?v=[0-9a-f]{10}"')
        self.assertRegex(text, r'"web/nest-logo-light\.png\?v=[0-9a-f]{10}"')

        for asset, ct in (("/web/nest-monitor.css", "text/css"),
                          ("/web/nest-monitor.js", "text/javascript"),
                          ("/web/nest-logo-light.png", "image/png"),
                          ("/web/nest-logo-dark.png", "image/png")):
            c, h, b = _get(self.port, asset)
            self.assertEqual(c, 200, asset)
            self.assertIn(ct, h["content-type"])
            self.assertGreater(len(b), 100)

    def test_monitor_split_port_web_only(self):
        api_port, web_port = _free_port(), _free_port()
        tok = ByteTokenizer()
        svc = Service(RecordingEngine(tok, "hi", max_context=CTX), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        split_httpd = serve(svc, host="127.0.0.1", port=api_port, web_host="127.0.0.1", web_port=web_port)
        try:
            self.assertEqual(_get(api_port, "/monitor")[0], 404)
            c, _, body = _get(web_port, "/monitor")
            self.assertEqual(c, 200)
            self.assertIn(f":{api_port}/".encode(), body)
        finally:
            split_httpd.shutdown()
            split_httpd.server_close()


if __name__ == "__main__":
    unittest.main()
