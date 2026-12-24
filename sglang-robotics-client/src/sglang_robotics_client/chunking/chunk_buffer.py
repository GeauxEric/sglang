# SPDX-License-Identifier: Apache-2.0
"""Action-chunk buffer for real-time chunking (RTC) clients.

The buffer sits between the control loop and the inference worker. It holds the current action
chunk, hands the controller one row per tick, decides when to ask for the next chunk, builds the
request (with RTC guidance), and splices replies in at "now".

It is pure logic: no threads, queues, sockets or clocks. One thread (the control loop) owns it
and makes every call. Time is counted in executed rows ("steps"), not seconds.

Typical control tick (integration code, not part of this module)::

    obs = read_sensors()
    if buf.should_request():
        worker.submit(buf.request(obs))        # worker calls HttpActionClient.generate
    for reply in worker.drain():               # ChunkReply objects, success or failure
        buf.accept(reply)
    action = buf.pop()
    if action is None:
        hold_position()                        # controller owns the safety reaction
    else:
        send_command(action)

Design decisions this interface encodes:
1. Tick-driven: ``step`` advances once per ``pop()`` that returns a row. No ``now`` anywhere.
2. Replace-only splice, RTC on or off. The server does the inpainting.
3. Fixed inference delay ``d`` (config). Learned delay is deferred.
4. No committed prefix: the client never copies old rows into a new chunk.
5. Failures arrive as ``ChunkReply(actions=None)``. No error types in the buffer.
6. Trigger: request once ``s_min`` rows of the current chunk have executed. No ``health()``;
   read-only ``rows_left`` / ``in_flight`` instead. Empty buffer: ``pop()`` returns ``None``
   and does not advance ``step``.
"""

from __future__ import annotations

import enum

import msgspec
import numpy as np

from sglang_robotics_client.models import Observation, Parameters


class ChunkBufferConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Static configuration. Validated once, at ``ChunkBuffer`` construction.

    Attributes:
        action_horizon: Rows per chunk, ``H``. Take it from the server's policy metadata
            (50 for Pi0.5). Not a tuning knob.
        s_min: Rows of the current chunk to execute before requesting the next one (the RTC
            paper's minimum execution horizon; paper uses 25 with ``H = 50``).
            ``s_min = action_horizon`` gives synchronous behaviour: run the chunk dry, then ask.
        inference_delay: Fixed ``d``, in rows: how many rows the robot is expected to execute
            while inference runs. Sent to the server as ``rtc_guidance.inference_delay``.
            Size it as ``ceil(p95_latency / control_period)``.
        rtc: Send RTC guidance (unexecuted rows + ``d``) with each request. Pi0.5 only; the
            server rejects it for other policies and with ``deadline_ms``.

    Raises:
        ValueError: (at ``ChunkBuffer`` construction) if ``action_horizon < 1``,
            ``not 1 <= s_min <= action_horizon``, ``inference_delay < 0``, or, with ``rtc``,
            ``inference_delay > action_horizon - s_min`` (the server requires ``d`` <= rows
            sent, and at least ``H - s_min`` rows are sent).
    """

    action_horizon: int
    s_min: int
    inference_delay: int
    rtc: bool = True


class ChunkRequest(msgspec.Struct, frozen=True, kw_only=True):
    """A request for the next chunk, produced by ``ChunkBuffer.request``.

    Self-contained: the worker needs nothing else to call the server, and the reply only needs
    ``request_id`` echoed back.

    Attributes:
        request_id: Sequence number, unique within one buffer (like a ROS service sequence
            number). Monotonic, so tests are deterministic.
        start_step: ``ChunkBuffer.step`` when the observation was taken. Row 0 of the reply
            lines up with this step.
        observation: The observation snapshot passed to ``request``.
        parameters: Caller's parameters, plus ``extra["rtc_guidance"]`` when RTC is on:
            ``{"actions": <unexecuted rows, [k, action_dim]>, "inference_delay": d}``.
    """

    request_id: int
    start_step: int
    observation: Observation
    parameters: Parameters


class ChunkReply(msgspec.Struct, frozen=True, kw_only=True):
    """The worker's answer to one ``ChunkRequest``: a chunk, or nothing.

    A failed call (timeout, HTTP error, malformed reply) is a reply with ``actions=None``. The
    worker catches the client's exceptions, handles them as it sees fit (log, stop on 4xx), and
    still sends this reply so the buffer can clear its in-flight request.

    Attributes:
        request_id: Copied from the ``ChunkRequest``.
        actions: The new chunk, ``[action_horizon, action_dim]``, in the same action space the
            server returns; or ``None`` if the call failed.
        reason: Free text for logs when ``actions`` is ``None``. The buffer never reads it.
    """

    request_id: int
    actions: np.ndarray | None
    reason: str | None = None

    @classmethod
    def ok(cls, request: ChunkRequest, actions: np.ndarray) -> ChunkReply:
        """Successful reply for ``request``."""
        return cls(request_id=request.request_id, actions=actions)

    @classmethod
    def failed(cls, request: ChunkRequest, reason: str | None = None) -> ChunkReply:
        """Failure reply for ``request``; ``reason`` is for logs only."""
        return cls(request_id=request.request_id, actions=None, reason=reason)


class AcceptOutcome(enum.Enum):
    """What ``ChunkBuffer.accept`` did with a reply."""

    SPLICED = "spliced"
    """The chunk replaced the plan from the current step."""

    FAILED = "failed"
    """``actions`` was ``None``. In-flight cleared, plan unchanged."""

    STALE = "stale"
    """``request_id`` is not the one in flight. Ignored entirely."""

    INVALID = "invalid"
    """Wrong shape (not ``[action_horizon, action_dim]``, or ``action_dim`` differs from the
    current chunk's), non-finite values, or every row is already in the past
    (``offset >= action_horizon``). In-flight cleared, plan unchanged."""


class AcceptResult(msgspec.Struct, frozen=True, kw_only=True):
    """Result of ``ChunkBuffer.accept``.

    Attributes:
        outcome: See ``AcceptOutcome``.
        offset: Rows executed while the request was in flight (``step - start_step``), i.e.
            the measured inference delay. ``None`` for ``STALE``. Observability only: it does
            not change ``inference_delay``.
    """

    outcome: AcceptOutcome
    offset: int | None = None


class ChunkBuffer:
    """Holds the current action chunk and decides when and what to request next.

    Single owner: every method must be called from the same thread or event loop (the control
    loop). Not thread-safe by design.

    State: the current chunk and the step its row 0 lines up with, the global ``step`` counter,
    and at most one in-flight request.
    """

    def __init__(self, config: ChunkBufferConfig) -> None:
        """Create an empty buffer at ``step == 0`` with nothing in flight.

        Raises:
            ValueError: If ``config`` is inconsistent (see ``ChunkBufferConfig``).
        """
        _validate_config(config)
        self._config = config
        self._step = 0
        # Current chunk, all ``action_horizon`` rows; row ``i`` runs at step ``_chunk_start + i``.
        self._chunk: np.ndarray | None = None
        self._chunk_start = 0
        self._pending: ChunkRequest | None = None
        # Not reset by ``reset()``, so replies to requests from before a reset come back STALE.
        self._next_request_id = 0

    # ----- read-only state -------------------------------------------------------------------

    @property
    def step(self) -> int:
        """Rows executed since construction or ``reset``. Advances only when ``pop`` returns a row."""
        return self._step

    @property
    def rows_left(self) -> int:
        """Rows of the current chunk not yet executed. 0 before the first chunk and when starved."""
        if self._chunk is None:
            return 0
        return len(self._chunk) - self._rows_executed()

    @property
    def in_flight(self) -> bool:
        """True between ``request`` and the ``accept`` of its reply (any non-``STALE`` outcome)."""
        return self._pending is not None

    # ----- requesting --------------------------------------------------------------------------

    def should_request(self) -> bool:
        """Whether the caller should take an observation and call ``request`` now.

        True when nothing is in flight and either the buffer is empty or at least ``s_min``
        rows of the current chunk have executed. Cheap; call it every tick before reading
        sensors.
        """
        if self._pending is not None:
            return False
        return self.rows_left == 0 or self._rows_executed() >= self._config.s_min

    def request(
        self, observation: Observation, parameters: Parameters | None = None
    ) -> ChunkRequest:
        """Build the next request and mark it in flight.

        ``start_step`` is the current ``step``. With ``rtc`` on and rows left, the request
        carries the unexecuted rows of the current chunk and ``inference_delay`` in
        ``parameters.extra["rtc_guidance"]``. With no rows left (startup, starved,
        ``s_min == action_horizon``) no guidance is sent.

        The delay sent is ``min(inference_delay, rows_left)``, because the server requires
        ``d <= rows sent``. This only bites when the request goes out late (after a failure,
        more than ``s_min`` rows have run); on-time requests always send the configured ``d``.

        Args:
            observation: Snapshot taken this tick. Stored in the request as is.
            parameters: Base parameters (prompt options, noise, ...). Not mutated; a copy with
                ``rtc_guidance`` added is put in the request.

        Raises:
            RuntimeError: If a request is already in flight (call ``should_request`` first).
        """
        if self._pending is not None:
            raise RuntimeError(
                f"request {self._pending.request_id} is still in flight; "
                "call should_request() before request()"
            )
        if parameters is None:
            parameters = Parameters()
        rows_left = self.rows_left
        if self._config.rtc and rows_left > 0:
            assert self._chunk is not None
            guidance = {
                # A copy: the plan may be replaced while the worker still holds the request.
                "actions": self._chunk[self._rows_executed() :].copy(),
                "inference_delay": min(self._config.inference_delay, rows_left),
            }
            parameters = msgspec.structs.replace(
                parameters, extra={**parameters.extra, "rtc_guidance": guidance}
            )
        request = ChunkRequest(
            request_id=self._next_request_id,
            start_step=self._step,
            observation=observation,
            parameters=parameters,
        )
        self._next_request_id += 1
        self._pending = request
        return request

    # ----- receiving ---------------------------------------------------------------------------

    def accept(self, reply: ChunkReply) -> AcceptResult:
        """Apply a reply from the worker.

        - ``request_id`` not in flight: ``STALE``, nothing changes.
        - ``actions is None``: ``FAILED``; clear in-flight, keep the plan.
        - Bad shape, non-finite values, or ``offset >= action_horizon``: ``INVALID``; clear
          in-flight, keep the plan.
        - Otherwise ``SPLICED``: skip the first ``offset = step - start_step`` rows (they are
          in the past) and replace the plan with the rest. Never appends after the old chunk.

        Never raises for a bad reply; bad replies are an expected outcome, reported in the
        result.
        """
        pending = self._pending
        if pending is None or reply.request_id != pending.request_id:
            return AcceptResult(outcome=AcceptOutcome.STALE)
        self._pending = None
        offset = self._step - pending.start_step
        if reply.actions is None:
            return AcceptResult(outcome=AcceptOutcome.FAILED, offset=offset)
        actions = reply.actions
        if not self._is_valid_chunk(actions) or offset >= self._config.action_horizon:
            return AcceptResult(outcome=AcceptOutcome.INVALID, offset=offset)
        # Keep the whole chunk aligned to its start step; rows before ``offset`` are never popped.
        self._chunk = np.array(actions, copy=True)
        self._chunk_start = pending.start_step
        return AcceptResult(outcome=AcceptOutcome.SPLICED, offset=offset)

    # ----- consuming ---------------------------------------------------------------------------

    def pop(self) -> np.ndarray | None:
        """Return the row for this tick and advance ``step`` by one.

        Returns ``None`` (and leaves ``step`` unchanged) when no rows are left. The caller
        decides how to react (hold, brake, stop); the buffer never repeats a row.
        """
        if self.rows_left == 0:
            return None
        assert self._chunk is not None
        row = self._chunk[self._rows_executed()].copy()
        self._step += 1
        return row

    def reset(self) -> None:
        """Drop the plan and any in-flight request; ``step`` back to 0. For a new episode.

        A reply to a request made before ``reset`` is ``STALE`` afterwards.
        """
        self._step = 0
        self._chunk = None
        self._chunk_start = 0
        self._pending = None

    # ----- internals ---------------------------------------------------------------------------

    def _rows_executed(self) -> int:
        """Rows of the current chunk already executed (the paper's ``t``); may include the
        rows that ran while its request was in flight."""
        return self._step - self._chunk_start

    def _is_valid_chunk(self, actions: object) -> bool:
        if not isinstance(actions, np.ndarray) or actions.ndim != 2:
            return False
        if actions.shape[0] != self._config.action_horizon or actions.shape[1] < 1:
            return False
        if self._chunk is not None and actions.shape[1] != self._chunk.shape[1]:
            return False
        if actions.dtype.kind not in "iuf":
            return False
        return bool(np.isfinite(actions).all())


def _validate_config(config: ChunkBufferConfig) -> None:
    horizon = config.action_horizon
    if horizon < 1:
        raise ValueError(f"action_horizon must be >= 1, got {horizon}")
    if not 1 <= config.s_min <= horizon:
        raise ValueError(
            f"s_min must be in [1, action_horizon={horizon}], got {config.s_min}"
        )
    if config.inference_delay < 0:
        raise ValueError(f"inference_delay must be >= 0, got {config.inference_delay}")
    if config.rtc and config.inference_delay > horizon - config.s_min:
        raise ValueError(
            f"with rtc, inference_delay ({config.inference_delay}) must be <= "
            f"action_horizon - s_min ({horizon - config.s_min}): the server requires "
            "inference_delay <= rows sent"
        )
