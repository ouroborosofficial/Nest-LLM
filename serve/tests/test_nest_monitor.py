"""Nest Monitor UI route, versioned assets, split-port isolation, and configurable auto-open tests."""
from __future__ import annotations

import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import server  # noqa: E402
from serve.config import build_parser, model_settings  # noqa: E402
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
                          ("/web/nest-theme.css", "text/css"),
                          ("/web/nest-logo-light.png", "image/png"),
                          ("/web/nest-logo-dark.png", "image/png")):
            c, h, b = _get(self.port, asset)
            self.assertEqual(c, 200, asset)
            self.assertIn(ct, h["content-type"])
            self.assertGreater(len(b), 100)

        c, _, root_body = _get(self.port, "/")
        self.assertEqual(c, 200)
        self.assertRegex(root_body.decode("utf-8"), r'"web/nest-theme\.css\?v=[0-9a-f]{10}"')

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


class NestMonitorAutoOpen(unittest.TestCase):
    """Configurable auto-open of /monitor on load, plus TUI-only opt-out via CLI, config JSON, and env."""

    def _parse(self, cli: list[str], cfg: dict | None = None):
        ap = build_parser()
        if cfg is None:
            a, used, _, _ = model_settings(ap, cli)[0]
            return a, used
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt"}], **cfg}), encoding="utf-8")
            a, used, _, _ = model_settings(ap, ["--config", str(p), *cli])[0]
            return a, used

    def test_cli_and_config_parsing(self):
        self.assertTrue(self._parse([])[0].open)
        self.assertFalse(self._parse(["--no-open"])[0].open)
        self.assertTrue(self._parse(["--open"])[0].open)
        self.assertFalse(self._parse([], {"server": {"open": False}})[0].open)
        self.assertTrue(self._parse([], {"server": {"open": True}})[0].open)
        self.assertTrue(self._parse(["--open"], {"server": {"open": False}})[0].open)
        self.assertFalse(self._parse(["--no-open"], {"server": {"open": True}})[0].open)

    def test_should_auto_open_precedence_and_guards(self):
        # Default ON on interactive desktop runs (Windows, macOS, Linux with DISPLAY or WAYLAND_DISPLAY).
        a, used = self._parse([])
        self.assertTrue(server.should_auto_open(a, [], used, env={}, platform="win32", in_test=False))
        self.assertTrue(server.should_auto_open(a, [], used, env={}, platform="darwin", in_test=False))
        self.assertTrue(server.should_auto_open(a, [], used, env={"DISPLAY": ":0"}, platform="linux", in_test=False))
        self.assertTrue(server.should_auto_open(a, [], used, env={"WAYLAND_DISPLAY": "wayland-0"}, platform="linux", in_test=False))

        # Automatic safety guards on default (no explicit --open).
        self.assertFalse(server.should_auto_open(a, [], used, env={}, platform="linux", in_test=False))
        self.assertFalse(server.should_auto_open(a, [], used, env={"CI": "true"}, platform="win32", in_test=False))
        self.assertFalse(server.should_auto_open(a, [], used, env={"GITHUB_ACTIONS": "true"}, platform="win32", in_test=False))
        self.assertFalse(server.should_auto_open(a, [], used, env={"SSH_CONNECTION": "1 2 3 4"}, platform="win32", in_test=False))
        self.assertFalse(server.should_auto_open(a, [], used, env={}, platform="win32", in_test=True))

        # --mock-engine skips auto-open by default, but explicit --open overrides it.
        a_mock, used_mock = self._parse(["--mock-engine"])
        self.assertFalse(server.should_auto_open(a_mock, ["--mock-engine"], used_mock, env={}, platform="win32", in_test=False))
        a_mock_open, used_mock_open = self._parse(["--mock-engine", "--open"])
        self.assertTrue(server.should_auto_open(a_mock_open, ["--mock-engine", "--open"], used_mock_open, env={}, platform="linux", in_test=True))

        # Environment variables disable or force auto-open when neither CLI nor config sets open.
        for bad_off in ({"NEST_OPEN": "0"}, {"NEST_OPEN": "false"}, {"NEST_OPEN": "off"}, {"NEST_OPEN": "no"},
                        {"BASALT_OPEN": "0"}, {"NEST_NO_OPEN": "1"}, {"BASALT_NO_OPEN": "true"}):
            self.assertFalse(server.should_auto_open(a, [], used, env=bad_off, platform="win32", in_test=False), bad_off)
        self.assertTrue(server.should_auto_open(a, [], used, env={"NEST_OPEN": "1"}, platform="linux", in_test=True))
        with self.assertRaisesRegex(ValueError, "NEST_OPEN"):
            server.should_auto_open(a, [], used, env={"NEST_OPEN": "maybe"}, platform="win32", in_test=False)

        # Config JSON beats env; CLI beats both config JSON and env.
        a_cfg_off, used_cfg_off = self._parse([], {"server": {"open": False}})
        self.assertFalse(server.should_auto_open(a_cfg_off, [], used_cfg_off, env={"NEST_OPEN": "1"}, platform="win32", in_test=False))
        a_cfg_on, used_cfg_on = self._parse([], {"server": {"open": True}})
        self.assertTrue(server.should_auto_open(a_cfg_on, [], used_cfg_on, env={"NEST_OPEN": "0"}, platform="win32", in_test=False))
        a_cli_on, used_cli_on = self._parse(["--open"], {"server": {"open": False}})
        self.assertTrue(server.should_auto_open(a_cli_on, ["--open"], used_cli_on, env={"NEST_OPEN": "0"}, platform="linux", in_test=True))
        a_cli_off, used_cli_off = self._parse(["--no-open"], {"server": {"open": True}})
        self.assertFalse(server.should_auto_open(a_cli_off, ["--no-open"], used_cli_off, env={"NEST_OPEN": "1"}, platform="win32", in_test=False))

    def test_open_monitor_page_logs_and_survives_browser_error(self):
        out = io.StringIO()
        with mock.patch("webbrowser.open", return_value=True) as wb, mock.patch.object(sys, "stdout", out):
            server.open_monitor_page("http://127.0.0.1:8080/monitor")
        wb.assert_called_once_with("http://127.0.0.1:8080/monitor")
        self.assertIn("opened http://127.0.0.1:8080/monitor (--no-open for TUI only)", out.getvalue())

        out = io.StringIO()
        with mock.patch("webbrowser.open", side_effect=OSError("no browser")), mock.patch.object(sys, "stdout", out):
            server.open_monitor_page("http://127.0.0.1:8080/monitor")
        self.assertIn("could not open http://127.0.0.1:8080/monitor", out.getvalue())

    def _run_main_load(self, cfg: dict, argv: tuple[str, ...] = (), extra_env: dict[str, str] | None = None):
        """Run server.main() with a mocked non-lazy load and return (code, opened_urls)."""
        opened: list[str] = []
        made: list = []
        checks: list = []
        real_sleep = time.sleep
        real_thread = threading.Thread

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)

        def thread(*a, **k):
            t = real_thread(*a, **k)
            if k.get("name") == "register":
                checks.append(t)
            return t

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)
            if made[0].done:
                if checks:
                    checks[0].join(30)
                    if made[0].fatal is not None:
                        return
                raise KeyboardInterrupt
            real_sleep(0.01)

        def fast_load(svc):
            svc.on_loaded()

        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "eng"
            eng.write_bytes(b"")
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps({"version": 2, **cfg}), encoding="utf-8")
            for entry in cfg.get("models", []):
                (Path(d) / entry["model"]).write_bytes(b"")
            args = ["server", "--config", str(conf), "--engine-bin", str(eng), "--port", "8099", *argv]
            tok = {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"}
            clean_env = {k: v for k, v in os.environ.items()
                         if k not in ("NEST_OPEN", "BASALT_OPEN", "NEST_NO_OPEN", "BASALT_NO_OPEN",
                                      "CI", "GITHUB_ACTIONS", "SSH_CONNECTION", "SSH_TTY")}
            if extra_env:
                clean_env.update(extra_env)
            with mock.patch.object(sys, "argv", args), \
                    mock.patch.object(sys, "stderr", io.StringIO()), \
                    mock.patch.object(sys, "stdout", io.StringIO()), \
                    mock.patch.dict("os.environ", clean_env, clear=True), \
                    mock.patch.object(server, "_is_test_runner", return_value=False), \
                    mock.patch.object(server, "_is_headless_env", return_value=False), \
                    mock.patch.object(server, "signal"), \
                    mock.patch.object(server, "check_listener"), \
                    mock.patch.object(Service, "start_load", fast_load), \
                    mock.patch("webbrowser.open", side_effect=lambda url: (opened.append(url), True)[1]), \
                    mock.patch("serve.engine.modelfile.model_config", side_effect=lambda spec, binary: {
                        "args": [], "engine_bin": str(eng), "log": None, "tokenizer": tok, "model_name": Path(spec.path).name}), \
                    mock.patch("serve.start_models.model_plan", return_value={"devices": "0", "cards": [{"smi": 0}]}), \
                    mock.patch.object(server, "flag_refused", return_value=False), \
                    mock.patch.object(server, "engine_flags_of", return_value=set()), \
                    mock.patch.object(server, "Registry", Spy), \
                    mock.patch.object(server.threading, "Thread", thread), \
                    mock.patch.object(server.time, "sleep", sleep), \
                    mock.patch.object(server, "serve", return_value=mock.MagicMock()):
                try:
                    code = server.main()
                except SystemExit as e:
                    code = e.code
        return code, opened

    def test_main_auto_opens_monitor_on_load_and_respects_opt_outs(self):
        base = {"models": [{"model": "a.basalt"}]}
        # Default: auto-opens /monitor once weights load.
        code, opened = self._run_main_load(base)
        self.assertEqual(code, 0)
        self.assertEqual(opened, ["http://127.0.0.1:8099/monitor"])

        # --no-open: TUI-only.
        code, opened = self._run_main_load(base, argv=("--no-open",))
        self.assertEqual(code, 0)
        self.assertEqual(opened, [])

        # NEST_OPEN=0: TUI-only globally; --open still overrides it.
        code, opened = self._run_main_load(base, extra_env={"NEST_OPEN": "0"})
        self.assertEqual(code, 0)
        self.assertEqual(opened, [])
        code, opened = self._run_main_load(base, argv=("--open",), extra_env={"NEST_OPEN": "0"})
        self.assertEqual(code, 0)
        self.assertEqual(opened, ["http://127.0.0.1:8099/monitor"])

        # Config "server": {"open": false}: TUI-only; CLI --open overrides it.
        code, opened = self._run_main_load({**base, "server": {"open": False}})
        self.assertEqual(code, 0)
        self.assertEqual(opened, [])
        code, opened = self._run_main_load({**base, "server": {"open": False}}, argv=("--open",))
        self.assertEqual(code, 0)
        self.assertEqual(opened, ["http://127.0.0.1:8099/monitor"])

        # --host 0.0.0.0 normalizes the browser URL to 127.0.0.1 so Windows browsers can open it.
        code, opened = self._run_main_load(base, argv=("--host", "0.0.0.0"))
        self.assertEqual(code, 0)
        self.assertEqual(opened, ["http://127.0.0.1:8099/monitor"])


if __name__ == "__main__":
    unittest.main()
