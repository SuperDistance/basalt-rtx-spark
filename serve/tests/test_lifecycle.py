"""Model discovery, on-demand loading and safe unloading over the actual HTTP API."""
import json
import io
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.engine.errors import EngineDied, EngineStuck
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


class ResidentEngine(ProcessEngine):
    takes_text = False      # its generate() is the mock engine's: ids only
    def __init__(self, tok):
        self.reply = MockEngine(tok, "Hello.", max_context=4096)
        self.max_context, self.info, self.last = 4096, {}, {}
        self.loaded, self.starts, self.closes = False, 0, 0
        self.unloaded = True
        self.progress = None

    def alive(self):
        return self.loaded

    def exit_code(self):
        return None

    def restart(self):
        self.loaded = True
        self.starts += 1
        self.unloaded = False

    def close(self):
        self.loaded = False
        self.closes += 1

    def unload(self):
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        yield from self.reply.generate(*args, **kwargs)


class Lifecycle(unittest.TestCase):
    def test_close_sends_eof_before_waiting_for_windows_reader(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = lambda **kwargs: self.assertTrue(proc.stdin.closed)
        engine.proc = proc
        engine.close()
        self.assertIsNone(engine.proc)
        proc.kill.assert_not_called()

    def test_close_does_not_forget_a_process_still_exiting(self):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 2)
        engine.proc = proc
        with self.assertRaisesRegex(EngineStuck, "still releasing"):
            engine.close()
        self.assertIs(engine.proc, proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_close_terminates_before_it_kills(self):
        # an engine that ignores QUIT is terminated first; kill is the last resort
        engine = ProcessEngine("missing-executable", [], lazy=True)
        proc = mock.Mock()
        proc.stdin, proc.stdout = io.StringIO(), io.StringIO()
        proc.poll.side_effect = [None, 0]
        proc.wait.side_effect = [subprocess.TimeoutExpired("engine", 20), 0]
        engine.proc = proc
        engine.close()
        proc.terminate.assert_called_once()
        proc.kill.assert_not_called()
        self.assertIsNone(engine.proc)

    def test_native_lazy_constructor_does_not_start_a_process(self):
        engine = ProcessEngine("missing-executable", ["--max-context", "16384"], lazy=True)
        self.assertFalse(engine.alive())
        self.assertEqual(engine.max_context, 16384)
        self.assertIsNone(engine.exit_code())
        engine.close()

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") else json.loads(data)

    def test_discover_chat_unload_and_stream_reload(self):
        self.assertEqual(self.request("/api/health")[1]["service"], "basalt")
        self.assertFalse(self.request("/v1/status")[1]["loaded"])
        self.assertEqual(self.request("/v1/models")[1]["data"][0]["status"]["value"], "unloaded")
        self.assertTrue(self.request("/props")[1]["models_autoload"])
        self.assertEqual(self.engine.starts, 0)
        chat = {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
        for _ in range(2):
            code, answer = self.request("/v1/chat/completions", chat)
            self.assertEqual(code, 200)
            self.assertEqual(answer["choices"][0]["message"]["content"], "Hello.")
        self.assertEqual(self.engine.starts, 1)
        self.assertFalse(self.request("/v1/unload", {})[1]["loaded"])
        code, stream = self.request("/v1/chat/completions", {**chat, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("data: [DONE]", stream)
        self.assertEqual(self.engine.starts, 2)

    def test_a_missing_engine_binary_is_a_503_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            engine = ProcessEngine(str(Path(d) / "no-such-engine"), [], log=str(log), lazy=True)
            self.svc.engine = engine
            chat = {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}
            with mock.patch("serve.engine.process.narrate_start", lambda *a, **k: None):
                for stream in (False, True):
                    with self.subTest(stream=stream):
                        code, body = self.request("/v1/chat/completions", {**chat, "stream": stream})
                        self.assertEqual(code, 503, body)
                        self.assertIn("the engine could not be started", body["error"]["message"])
                        self.assertIn("no-such-engine", body["error"]["message"])
                        self.assertIsNone(engine.proc)
                        self.assertFalse(engine.starting)

    def test_busy_auth_and_foreign_origin_cannot_unload(self):
        self.engine.loaded = True
        with self.svc.fifo:
            self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.svc.api_key = "local-secret"
        self.assertEqual(self.request("/v1/unload", {})[0], 401)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret",
                                                        "Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.engine.closes, 0)
        self.assertTrue(self.engine.loaded)
        self.assertEqual(self.request("/v1/unload", {}, {"Authorization": "Bearer local-secret"})[0], 200)

    def test_an_engine_that_died_on_load_is_reported_as_such(self):
        # EngineDied is a RuntimeError: it keeps its own answer ("the next request restarts it")
        def died():
            raise EngineDied("the engine ended while it started")
        self.engine.restart = died
        code, body = self.request("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}]})
        self.assertEqual(code, 503)
        self.assertIn("the next request restarts it", body["error"]["message"])

    def test_explicit_load_and_model_matching(self):
        self.assertEqual(self.request("/v1/load", {"model": "other-model"})[0], 404)
        self.assertEqual(self.engine.starts, 0)
        before = time.time()
        code, status = self.request("/v1/load", {"model": self.svc.model})
        self.assertEqual(code, 200)
        self.assertTrue(status["loaded"])
        self.assertEqual(self.engine.starts, 1)
        self.assertGreaterEqual(self.svc.last_request_at, before)
        self.svc.status["queued"] = 1
        self.assertEqual(self.request("/v1/load", {})[0], 409)
        self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.assertEqual(self.engine.closes, 0)
        self.assertEqual(self.request("/v1/load", {}, {"Content-Type": "text/plain"})[0], 415)

    CHAT = {"model": "basalt", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32, "reasoning_effort": "none"}

    def test_park_holds_the_model_until_unpark(self):
        self.svc.PARK_SETTLE_S = 0.0
        self.assertEqual(self.request("/v1/chat/completions", self.CHAT)[0], 200)
        code, out = self.request("/v1/park", {})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["status"], "parked")
        self.assertTrue(out["was_loaded"])
        self.assertFalse(self.engine.loaded)
        self.assertEqual(self.request("/v1/models")[1]["data"][0]["status"]["value"], "parked")
        self.assertTrue(self.request("/v1/status")[1]["park"]["parked"])
        self.assertTrue(self.request("/api/health")[1]["parked"])
        self.assertEqual(self.request("/metrics")[1]["live"]["state"], "parked")
        for stream in (False, True):
            code, body = self.request("/v1/chat/completions", {**self.CHAT, "stream": stream})
            self.assertEqual(code, 503)
            self.assertIn("/v1/unpark", body["error"]["message"])
        self.assertEqual(self.engine.starts, 1)                 # a request does not load a parked model
        self.assertEqual(self.request("/v1/park", {})[1]["status"], "parked")   # parking again: the same park
        code, out = self.request("/v1/unpark", {})
        self.assertEqual(code, 200, out)
        self.assertTrue(out["was_parked"])
        self.assertTrue(out["loaded"])
        self.assertEqual(self.engine.starts, 2)
        self.assertFalse(self.request("/v1/status")[1]["park"]["parked"])
        self.assertEqual(self.request("/v1/chat/completions", self.CHAT)[0], 200)

    def test_park_with_wake_on_request_loads_on_the_next_request(self):
        self.svc.PARK_SETTLE_S = 0.0
        self.engine.loaded = True
        self.assertEqual(self.request("/v1/park", {"wake_on_request": True})[1]["status"], "parked")
        self.assertEqual(self.request("/v1/chat/completions", self.CHAT)[0], 200)
        self.assertTrue(self.engine.loaded)
        self.assertIsNone(self.svc.parked)

    def test_load_ends_a_park(self):
        self.svc.PARK_SETTLE_S = 0.0
        self.engine.loaded = True
        self.request("/v1/park", {})
        code, out = self.request("/v1/load", {})
        self.assertEqual(code, 200, out)
        self.assertTrue(self.engine.loaded)
        self.assertIsNone(self.svc.parked)

    def test_park_waits_for_running_requests_and_refuses_new_ones_meanwhile(self):
        self.svc.PARK_SETTLE_S = 0.0
        self.engine.loaded = True
        self.svc.status["queued"] = 1                          # a request that has not finished
        code, out = self.request("/v1/park", {"wait_s": 0.5})
        self.assertEqual(code, 409, out)
        self.assertTrue(self.engine.loaded)                     # it stays loaded
        self.assertFalse(self.svc.parking)
        import threading
        result = {}
        t = threading.Thread(target=lambda: result.update(park=self.request("/v1/park", {"wait_s": 10})))
        t.start()
        deadline = time.time() + 5
        while not self.svc.parking and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(self.svc.parking)
        self.assertEqual(self.request("/metrics")[1]["live"]["state"], "parking")
        with self.assertRaisesRegex(Exception, "being parked"):
            self.svc.ensure_loaded()                            # what a request arriving now gets (a 503)
        self.svc.status["queued"] = 0                           # the request finishes
        t.join(timeout=10)
        self.assertEqual(result["park"][0], 200, result)
        self.assertFalse(self.engine.loaded)

    def test_park_and_unpark_check_their_input_and_origin(self):
        self.engine.loaded = True
        self.assertEqual(self.request("/v1/park", {"wait_s": -1})[0], 400)
        self.assertEqual(self.request("/v1/park", {"wake_on_request": "yes"})[0], 400)
        self.assertEqual(self.request("/v1/park", {"model": "other-model"})[0], 404)
        self.assertEqual(self.request("/v1/park", {}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/park", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertTrue(self.engine.loaded)


if __name__ == "__main__":
    unittest.main()
