# SPDX-License-Identifier: Apache-2.0
"""A fixed-rate control loop that streams Pi0.5 action chunks with real-time chunking (RTC).

Two threads, two queues, one buffer:

    control thread (owns ChunkBuffer)            inference worker (owns nothing)
    ---------------------------------            -------------------------------
    every tick (e.g. 50 Hz):
      1. drain reply_q -> buffer.accept()  <---- reply_q <---- ChunkReply.ok / .failed
      2. buffer.should_request()?
           buffer.request(obs) ------------> request_q ---> client.generate(...)
      3. action = buffer.pop()
           None -> hold (robot keeps still)

The control thread never blocks on the network: it keeps executing rows from the current chunk
while the worker waits for the next one. ``ChunkBuffer`` is single-owner, so only the control
thread touches it; the two ``queue.Queue`` objects are the only shared state.

Time is counted in executed rows ("steps"). A reply's ``offset`` is how many rows ran while it
was in flight, i.e. the measured inference delay; ``--inference-delay`` (``d``) should be at
least its typical value. With RTC on, each request carries the unexecuted rows of the current
chunk and ``d`` as ``parameters.rtc_guidance``; the server then inpaints the first ``d`` rows of
the new chunk so they agree with what the robot is already doing, and the splice is smooth.

Observations are random (images and state shaped from ``/v1/actions/metadata``), so the actions
are meaningless: this exercises the timing and plumbing, not the policy.

Before the loop starts, ``--warmup`` requests are sent and discarded, as SGLang's action
benchmarks do: the server's first real requests pay one-time costs (lazy init, CUDA-graph
capture) that would otherwise stall the robot mid-run. For Pi0.5 the server's own
``--warmup-mode`` returns stub actions without running the model, so it does not cover this.

Usage::

    python examples/control_loop.py --url http://127.0.0.1:30000 --ticks 200
    python examples/control_loop.py --url http://127.0.0.1:30000 --hz 50 --s-min 25 \\
        --inference-delay 10 --ticks 500
"""

from __future__ import annotations

import argparse
import logging
import queue
import threading
import time

import msgspec
import numpy as np

from sglang_robotics_client import (
    AcceptOutcome,
    ActionClientError,
    ChunkBuffer,
    ChunkBufferConfig,
    ChunkReply,
    ChunkRequest,
    HttpActionClient,
    Observation,
    Parameters,
    PolicyMetadata,
)

log = logging.getLogger("control_loop")

# Put on the request queue to tell the worker to exit.
_STOP = None


# ----- inference worker (its own thread; never touches the buffer) --------------------------------


def inference_worker(
    client: HttpActionClient,
    request_q: queue.Queue[ChunkRequest | None],
    reply_q: queue.Queue[ChunkReply],
) -> None:
    """Turn each ``ChunkRequest`` into exactly one ``ChunkReply``, success or failure.

    Stateless and never retries: a retried request would carry an observation and RTC rows that
    are already stale. The control thread simply asks again on its next tick.
    """
    while True:
        req = request_q.get()
        if req is _STOP:
            return
        t0 = time.monotonic()
        try:
            result = client.generate(req.observation, parameters=req.parameters)
        except (
            Exception
        ) as exc:  # timeout, HTTP 4xx/5xx, bad reply, local validation, ...
            reason = f"{type(exc).__name__}: {exc}"
            log.warning("worker: request #%d failed: %s", req.request_id, reason)
            reply_q.put(ChunkReply.failed(req, reason))
            continue
        log.debug(
            "worker: request #%d done in %.1f ms (server id %s)",
            req.request_id,
            (time.monotonic() - t0) * 1e3,
            result.request_id,
        )
        reply_q.put(ChunkReply.ok(req, result.actions))


# ----- control loop (main thread; owns the buffer) -------------------------------------------------


class Summary(msgspec.Struct, kw_only=True):
    ticks: int = 0
    requests_sent: int = 0
    outcomes: dict[str, int] = msgspec.field(
        default_factory=lambda: {o.value: 0 for o in AcceptOutcome}
    )
    offsets: list[int] = []  # rows executed while in flight
    starved_ticks: int = 0  # ticks where pop() returned None and the robot held
    overruns: int = 0  # ticks that started late because the previous one ran long

    def log(self) -> None:
        o = self.outcomes
        log.info(
            "summary: %d ticks, %d requests, %d spliced, %d failed, %d invalid, %d stale, "
            "%d starved ticks, %d overruns",
            self.ticks,
            self.requests_sent,
            o["spliced"],
            o["failed"],
            o["invalid"],
            o["stale"],
            self.starved_ticks,
            self.overruns,
        )
        if self.offsets:
            log.info(
                "summary: offset (measured delay, rows) min %d / mean %.1f / max %d",
                min(self.offsets),
                sum(self.offsets) / len(self.offsets),
                max(self.offsets),
            )


def random_observation(
    meta: PolicyMetadata, task: str, rng: np.random.Generator
) -> Observation:
    """Stand-in for reading cameras and joint encoders, shaped from the server's metadata."""
    h, w = meta.image_size
    return Observation(
        task=task,
        images={
            key: rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            for key in meta.image_keys
        },
        state=rng.standard_normal(meta.state_dim).astype(np.float32),
    )


def run_control_loop(
    buffer: ChunkBuffer,
    meta: PolicyMetadata,
    request_q: queue.Queue[ChunkRequest | None],
    reply_q: queue.Queue[ChunkReply],
    *,
    ticks: int,
    hz: float,
    task: str,
    parameters: Parameters,
    seed: int = 0,
) -> Summary:
    """Run ``ticks`` control ticks at ``hz``. Returns counters for the summary."""
    rng = np.random.default_rng(seed)
    summary = Summary()
    period = 1.0 / hz
    next_tick = time.monotonic()
    starving = False

    for tick in range(ticks):
        summary.ticks += 1

        # 1. Take in finished replies. At most one is in flight, so this is 0 or 1 replies.
        while True:
            try:
                reply = reply_q.get_nowait()
            except queue.Empty:
                break
            res = buffer.accept(reply)
            summary.outcomes[res.outcome.value] += 1
            if res.offset is not None:
                summary.offsets.append(res.offset)
            log.info(
                "tick %4d step %4d: reply #%d %s offset=%s rows_left=%d%s",
                tick,
                buffer.step,
                reply.request_id,
                res.outcome.value.upper(),
                res.offset,
                buffer.rows_left,
                f" ({reply.reason})" if reply.reason else "",
            )

        # 2. Time to ask for the next chunk? (nothing in flight, and s_min rows ran or empty)
        if buffer.should_request():
            req = buffer.request(random_observation(meta, task, rng), parameters)
            request_q.put(req)  # non-blocking: the worker does the HTTP call
            summary.requests_sent += 1
            guidance = req.parameters.extra.get("rtc_guidance")
            log.info(
                "tick %4d step %4d: request #%d sent, rows_left=%d, rtc=%s",
                tick,
                buffer.step,
                req.request_id,
                buffer.rows_left,
                (
                    f"{len(guidance['actions'])} rows, d={guidance['inference_delay']}"
                    if guidance
                    else "none"
                ),
            )

        # 3. Execute one row. A real robot would send it to the joint controller here.
        action = buffer.pop()
        if action is None:
            # Empty buffer (startup, or the reply is late): hold position. The buffer never
            # repeats a row, so what "hold" means is the controller's call.
            summary.starved_ticks += 1
            if not starving:
                log.info("tick %4d step %4d: buffer empty, holding", tick, buffer.step)
            starving = True
        else:
            if starving:
                log.info("tick %4d step %4d: resumed", tick, buffer.step)
            starving = False

        # Fixed rate: sleep to the next tick boundary. If this tick ran long, skip ahead
        # rather than bursting to catch up.
        next_tick += period
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            summary.overruns += 1
            next_tick = time.monotonic()

    return summary


def warm_up(
    client: HttpActionClient,
    config: ChunkBufferConfig,
    meta: PolicyMetadata,
    *,
    count: int,
    task: str,
    parameters: Parameters,
    seed: int,
) -> None:
    """Send ``count`` blocking requests and discard the replies; the robot is not moving yet.

    Drives a throwaway buffer the same way the loop does, so every request after the first
    carries rtc_guidance: guided requests take a different server path (single request, no
    dynamic batching) and need warming too.

    Raises:
        ActionClientError, TimeoutError, ValueError: The server cannot serve; do not start.
    """
    rng = np.random.default_rng(seed)
    scratch = ChunkBuffer(config)
    for i in range(count):
        req = scratch.request(random_observation(meta, task, rng), parameters)
        t0 = time.monotonic()
        result = client.generate(req.observation, parameters=req.parameters)
        log.info(
            "warmup %d/%d: %.1f ms%s",
            i + 1,
            count,
            (time.monotonic() - t0) * 1e3,
            " (rtc)" if "rtc_guidance" in req.parameters.extra else "",
        )
        scratch.accept(ChunkReply.ok(req, result.actions))
        for _ in range(
            config.s_min
        ):  # pretend s_min rows ran, so the next request is guided
            scratch.pop()


# ----- wiring ---------------------------------------------------------------------------------------


def build_config(args: argparse.Namespace, meta: PolicyMetadata) -> ChunkBufferConfig:
    """Fill unset knobs from the action horizon so ``d <= action_horizon - s_min`` holds."""
    horizon = meta.action_horizon
    # Request the next chunk halfway through the current one (the RTC paper: 25 of 50).
    s_min = args.s_min if args.s_min is not None else max(1, horizon // 2)
    if args.inference_delay is not None:
        delay = args.inference_delay
    else:
        # ~100 ms at 50 Hz; clamp so the server's "d <= rows sent" rule always holds.
        delay = min(5, horizon - s_min)
    return ChunkBufferConfig(
        action_horizon=horizon,
        s_min=s_min,
        inference_delay=delay,
        rtc=not args.no_rtc,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
    )
    p.add_argument(
        "--url",
        default="http://127.0.0.1:30000",
        help="SGLang server root serving a Pi0.5 policy (default: %(default)s)",
    )
    p.add_argument(
        "--ticks",
        type=int,
        default=200,
        help="control ticks to run (default: %(default)s)",
    )
    p.add_argument(
        "--hz", type=float, default=50.0, help="control rate, Hz (default: %(default)s)"
    )
    p.add_argument(
        "--s-min",
        type=int,
        default=None,
        help="rows to execute before requesting the next chunk (default: action_horizon // 2)",
    )
    p.add_argument(
        "--inference-delay",
        type=int,
        default=None,
        help="d, rows expected to run during inference; ~ceil(p95 latency * hz) "
        "(default: min(5, action_horizon - s_min))",
    )
    p.add_argument(
        "--no-rtc", action="store_true", help="send no RTC guidance (plain chunking)"
    )
    p.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="flow-matching steps (default: server's)",
    )
    p.add_argument(
        "--task",
        default="pick up the cup",
        help="language instruction (default: %(default)r)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="per-request HTTP timeout, seconds (default: %(default)s)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for the random observations (default: %(default)s)",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="requests to send and discard before the loop starts (default: %(default)s)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s.%(msecs)03d %(threadName)-10s %(message)s",
        datefmt="%H:%M:%S",
    )

    with HttpActionClient(args.url, timeout=args.timeout) as client:
        # Fetched once here, before the worker starts; generate() reuses the cached copy.
        try:
            meta = client.metadata()
        except (ActionClientError, TimeoutError) as exc:
            log.error("cannot read policy metadata from %s: %s", args.url, exc)
            return 1
        log.info(
            "policy %s (%s): %d cameras %s at %dx%d, state_dim=%d, action [%d x %d]",
            meta.model,
            meta.policy_family,
            len(meta.image_keys),
            list(meta.image_keys),
            meta.image_size[0],
            meta.image_size[1],
            meta.state_dim,
            meta.action_horizon,
            meta.action_dim,
        )
        cfg = build_config(args, meta)
        try:
            buffer = ChunkBuffer(cfg)
        except ValueError as exc:
            log.error("bad buffer config: %s", exc)
            return 2
        log.info(
            "buffer: H=%d s_min=%d d=%d rtc=%s at %.0f Hz (one chunk lasts %.0f ms)",
            cfg.action_horizon,
            cfg.s_min,
            cfg.inference_delay,
            cfg.rtc,
            args.hz,
            cfg.action_horizon / args.hz * 1e3,
        )

        # The server turns off dynamic batching by itself for requests with rtc_guidance, so
        # the default RuntimeOptions are fine; passing allow_dynamic_batching=True would be a 400.
        parameters = Parameters(num_inference_steps=args.num_inference_steps)

        try:
            warm_up(
                client,
                cfg,
                meta,
                count=args.warmup,
                task=args.task,
                parameters=parameters,
                seed=args.seed,
            )
        except (ActionClientError, TimeoutError, ValueError) as exc:
            log.error("warmup failed, not starting the loop: %s", exc)
            return 1

        request_q: queue.Queue[ChunkRequest | None] = queue.Queue()
        reply_q: queue.Queue[ChunkReply] = queue.Queue()
        # From here on only the worker uses the client (HttpActionClient is not thread-safe).
        worker = threading.Thread(
            target=inference_worker,
            args=(client, request_q, reply_q),
            name="worker",
        )
        worker.start()
        summary = Summary()
        try:
            summary = run_control_loop(
                buffer,
                meta,
                request_q,
                reply_q,
                ticks=args.ticks,
                hz=args.hz,
                task=args.task,
                parameters=parameters,
                seed=args.seed,
            )
        except KeyboardInterrupt:
            log.info("interrupted")
        finally:
            # Clean shutdown: the worker finishes any call in progress (bounded by --timeout),
            # then sees the sentinel and exits.
            request_q.put(_STOP)
            worker.join()
        summary.log()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
