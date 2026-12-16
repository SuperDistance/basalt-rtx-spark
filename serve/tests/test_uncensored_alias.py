"""--uncensored-alias: one loaded model under two names. /v1/models lists both; a request naming the second runs with
the refusal vector on (experimental_speed_projection true), a request naming the first with it off; a request's own
experimental_speed_projection wins; without the option nothing is set."""
from __future__ import annotations

import http.client
import json
import threading
import unittest
from unittest import mock

from serve import ROOT
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer


class UncensoredAlias(unittest.TestCase):
    def start(self, uncensored: str | None):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="qwen")
        self.svc.uncensored_name = uncensored
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def chat(self, model, **extra):
        code, _ = self.call("POST", "/v1/chat/completions",
                            {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **extra})
        self.assertEqual(code, 200)
        return self.svc.engine.requests[-1][1].get("experimental_speed_projection")

    def test_both_names_are_listed(self):
        self.start("qwen-uncensored")
        code, body = self.call("GET", "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual([m["id"] for m in body["data"]], ["qwen", "qwen-uncensored"])
        self.assertIn("qwen-uncensored", self.svc.served_names())

    def test_the_name_picks_the_vector(self):
        self.start("qwen-uncensored")
        self.assertIs(self.chat("qwen-uncensored"), True)
        self.assertIs(self.chat("qwen"), False)

    def test_the_requests_own_setting_wins(self):
        self.start("qwen-uncensored")
        self.assertIs(self.chat("qwen-uncensored", experimental_speed_projection=False), False)
        self.assertIs(self.chat("qwen", experimental_speed_projection=True), True)

    def test_the_raw_completion_route_follows_the_name_too(self):
        self.start("qwen-uncensored")
        for model, on in (("qwen", False), ("qwen-uncensored", True)):
            code, _ = self.call("POST", "/v1/completions", {"model": model, "prompt": "hi", "max_tokens": 8})
            self.assertEqual(code, 200)
            self.assertIs(self.svc.engine.requests[-1][1].get("experimental_speed_projection"), on)

    def test_without_the_option_nothing_is_set(self):
        self.start(None)
        code, body = self.call("GET", "/v1/models")
        self.assertEqual([m["id"] for m in body["data"]], ["qwen"])
        self.assertIsNone(self.chat("qwen"))


class ProjectionGate(unittest.TestCase):
    """The engine's control-vector switch is one for every slot: stock and steered requests never run together."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok", max_context=4096), tok,
                           ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.svc.projection_gate = True
        self.cancel = threading.Event()

    def enter(self, on):
        """(admitted now, the generator): True when it passed at once, else it is parked at a keep-alive."""
        gen = self.svc._projection_gate({"experimental_speed_projection": on}, self.cancel)
        try:
            self.assertEqual(next(gen), ("ping", None))
            return False, gen
        except StopIteration as stop:
            self.assertIs(stop.value, True)
            return True, None

    def admitted_later(self, gen):
        try:
            next(gen)
            return False
        except StopIteration as stop:
            return stop.value is True

    def test_no_vector_no_gate(self):
        self.svc.projection_gate = False
        gen = self.svc._projection_gate({}, self.cancel)
        with self.assertRaises(StopIteration) as stop:
            next(gen)
        self.assertIsNone(stop.exception.value)

    def test_same_setting_runs_together_the_other_waits(self):
        with mock.patch("serve.service_turn.QUEUE_BEAT_S", 0.01):
            self.assertTrue(self.enter(True)[0])
            self.assertTrue(self.enter(None)[0])           # absent is on, as the engine has it
            ok, stock = self.enter(False)
            self.assertFalse(ok)
            ok, late = self.enter(True)                     # on runs, but stock waits: no overtaking
            self.assertFalse(ok)
            self.svc._projection_release()
            self.assertFalse(self.admitted_later(stock))    # one steered request still runs
            self.svc._projection_release()
            self.assertTrue(self.admitted_later(stock))     # the switch: stock runs alone
            self.assertFalse(self.admitted_later(late))
            self.svc._projection_release()
            self.assertTrue(self.admitted_later(late))
            self.assertEqual(self.svc.proj_waiting, {True: 0, False: 0})

    def test_a_cancelled_wait_gives_its_place_up(self):
        with mock.patch("serve.service_turn.QUEUE_BEAT_S", 0.01):
            self.assertTrue(self.enter(True)[0])
            ok, stock = self.enter(False)
            self.cancel.set()
            with self.assertRaises(StopIteration) as stop:
                next(stock)
            self.assertIs(stop.exception.value, False)
            self.assertEqual(self.svc.proj_waiting, {True: 0, False: 0})
            self.cancel.clear()
            self.assertTrue(self.enter(True)[0])            # nothing waits for the other setting any more


if __name__ == "__main__":
    unittest.main()
