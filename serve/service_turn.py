"""A request's wait for its turn: the VRAM resize queue, the control vector's setting and the single-stream FIFO,
with keep-alives."""
from __future__ import annotations

from serve.service_core import QUEUE_BEAT_S


class ServiceTurn:
    """Service's queue: where a request waits until the engine is its own."""

    def _vram_gate(self, cancel):
        """A request waits here while a resize is queued, with keep-alives; False when it was cancelled."""
        while True:
            with self.vram_cv:
                if self.vram_queued is None:
                    return True
                self.vram_cv.wait(timeout=QUEUE_BEAT_S)
                if self.vram_queued is None:
                    return True
            if cancel.is_set():
                return False
            yield "ping", None

    def _projection_gate(self, sampling, cancel):
        """With a control vector loaded, a request waits here, with keep-alives, until the running requests share its
        setting (experimental_speed_projection, on when absent): the engine's switch is one for every slot, so a stock
        and a steered request may not run at once. A request whose setting is running waits too while the other
        setting waits, so a switch is not held off. True: admitted (_projection_release at its end), False: cancelled
        while it waited, None: no vector, no gate."""
        if not self.projection_gate:
            return None
        on = (sampling or {}).get("experimental_speed_projection") is not False
        with self.proj_cv:
            self.proj_waiting[on] += 1
        try:
            while True:
                with self.proj_cv:
                    if self._projection_fits(on):
                        return True
                    self.proj_cv.wait(timeout=QUEUE_BEAT_S)
                    if self._projection_fits(on):
                        return True
                if cancel.is_set():
                    return False
                yield "ping", None
        finally:
            with self.proj_cv:
                self.proj_waiting[on] -= 1
                self.proj_cv.notify_all()

    def _projection_fits(self, on: bool) -> bool:
        """Under proj_cv: admit a request of setting `on` now (and count it) when nothing runs, or its setting runs
        and the other one is not waiting."""
        if self.proj_running == 0 or (self.proj_on == on and self.proj_waiting[not on] == 0):
            self.proj_on = on
            self.proj_running += 1
            return True
        return False

    def _projection_release(self) -> None:
        with self.proj_cv:
            self.proj_running -= 1
            self.proj_cv.notify_all()

    def _unqueue(self, wait_key) -> None:
        """The request is no longer waiting."""
        with self.status_lock:
            self.status["queued"] -= 1
            self.waiting.pop(id(wait_key), None)

    def _wait_turn(self, cancel, wait_key, turn, sampling=None):
        """Wait for the request's turn, yielding ("ping", None) keep-alives; the releases of the control vector's
        setting and of the FIFO are registered on `turn`. False when it was cancelled while queued (already unqueued,
        `turn` closed)."""
        try:
            open_gate = yield from self._vram_gate(cancel)   # a queued VRAM resize goes first
            if open_gate:
                proj = yield from self._projection_gate(sampling, cancel)   # a stock and a steered request never mix
                open_gate = proj is not False
                if proj:
                    turn.callback(self._projection_release)
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not open_gate:                            # cancelled while queued
            self._unqueue(wait_key)
            return False
        if getattr(self.engine, "batch", 0):         # batch slots run requests concurrently, so no fifo
            return True
        # A request waiting for the single turn sends a keep-alive now and then, so a client with a stream idle
        # timeout does not abort a healthy queued request; one that left while queued gives its place up.
        got = False
        try:
            while not got and not cancel.is_set():
                got = self.fifo.acquire(timeout=QUEUE_BEAT_S)
                if got:
                    turn.callback(self.fifo.release)
                elif cancel.is_set():
                    break
                else:
                    yield "ping", None
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            turn.close()                             # the control vector's setting, if it holds one
            self._unqueue(wait_key)
            raise
        if not got or cancel.is_set():
            turn.close()                             # cancellation may win while the FIFO is acquired
            self._unqueue(wait_key)
            return False
        return True
