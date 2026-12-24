# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ChunkBuffer: pure logic, no server, no threads."""

from __future__ import annotations

import numpy as np
import pytest

from sglang_robotics_client import (
    AcceptOutcome,
    ChunkBuffer,
    ChunkBufferConfig,
    ChunkReply,
    Observation,
    Parameters,
)

H = 10
A = 2


def _obs() -> Observation:
    return Observation(task="pick", images={}, state=np.zeros(3, dtype=np.float32))


def _chunk(base: float) -> np.ndarray:
    """Row i of the chunk is [base + i, -(base + i)], so every row is identifiable."""
    rows = base + np.arange(H, dtype=np.float32)
    return np.stack([rows, -rows], axis=1)


def _buf(s_min: int = 5, d: int = 2, rtc: bool = True) -> ChunkBuffer:
    return ChunkBuffer(
        ChunkBufferConfig(action_horizon=H, s_min=s_min, inference_delay=d, rtc=rtc)
    )


def _prime(buf: ChunkBuffer, base: float = 0.0) -> None:
    """Request and accept the first chunk at step 0."""
    req = buf.request(_obs())
    assert buf.accept(ChunkReply.ok(req, _chunk(base))).outcome is AcceptOutcome.SPLICED


def _pop_n(buf: ChunkBuffer, n: int) -> list[np.ndarray]:
    rows = [buf.pop() for _ in range(n)]
    assert all(r is not None for r in rows)
    return rows


# ----- config ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(action_horizon=0, s_min=1, inference_delay=0),
        dict(action_horizon=10, s_min=0, inference_delay=0),
        dict(action_horizon=10, s_min=11, inference_delay=0),
        dict(action_horizon=10, s_min=5, inference_delay=-1),
        dict(action_horizon=10, s_min=5, inference_delay=6),
    ],
)
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        ChunkBuffer(ChunkBufferConfig(**kwargs))


def test_large_delay_allowed_without_rtc():
    ChunkBuffer(
        ChunkBufferConfig(action_horizon=10, s_min=5, inference_delay=6, rtc=False)
    )


# ----- empty buffer and first chunk ----------------------------------------------------------


def test_empty_buffer():
    buf = _buf()
    assert buf.step == 0 and buf.rows_left == 0 and not buf.in_flight
    assert buf.pop() is None
    assert buf.step == 0, "pop on empty must not advance step"
    assert buf.should_request()


def test_first_request_has_no_guidance():
    buf = _buf()
    req = buf.request(_obs())
    assert req.request_id == 0 and req.start_step == 0
    assert "rtc_guidance" not in req.parameters.extra
    assert buf.in_flight and not buf.should_request()


def test_pop_returns_rows_in_order_and_counts_steps():
    buf = _buf()
    _prime(buf)
    assert buf.rows_left == H
    rows = _pop_n(buf, H)
    np.testing.assert_array_equal(np.stack(rows), _chunk(0.0))
    assert buf.step == H and buf.rows_left == 0
    assert buf.pop() is None and buf.step == H


def test_pop_returns_a_copy():
    buf = _buf()
    _prime(buf)
    row = buf.pop()
    row[:] = 999.0
    assert buf.pop()[0] == 1.0


# ----- trigger ---------------------------------------------------------------------------------


def test_should_request_after_s_min_rows():
    buf = _buf(s_min=5)
    _prime(buf)
    for _ in range(4):
        buf.pop()
        assert not buf.should_request()
    buf.pop()
    assert buf.should_request()


def test_synchronous_mode_waits_until_dry():
    buf = _buf(s_min=H, d=0)
    _prime(buf)
    _pop_n(buf, H - 1)
    assert not buf.should_request()
    buf.pop()
    assert buf.should_request()
    req = buf.request(_obs())
    assert "rtc_guidance" not in req.parameters.extra


def test_request_while_in_flight_raises():
    buf = _buf()
    buf.request(_obs())
    with pytest.raises(RuntimeError):
        buf.request(_obs())


# ----- RTC guidance ------------------------------------------------------------------------------


def test_request_carries_unexecuted_rows_and_delay():
    buf = _buf(s_min=5, d=2)
    _prime(buf)
    _pop_n(buf, 5)
    params = Parameters(num_inference_steps=10, extra={"keep": 1})
    req = buf.request(_obs(), params)
    g = req.parameters.extra["rtc_guidance"]
    np.testing.assert_array_equal(g["actions"], _chunk(0.0)[5:])
    assert g["inference_delay"] == 2
    assert req.start_step == 5
    assert req.parameters.num_inference_steps == 10
    assert req.parameters.extra["keep"] == 1
    assert "rtc_guidance" not in params.extra, "caller's parameters must not be mutated"


def test_late_request_clamps_delay_to_rows_left():
    buf = _buf(s_min=5, d=4)
    _prime(buf)
    _pop_n(buf, 8)  # request goes out late: only 2 rows left
    req = buf.request(_obs())
    g = req.parameters.extra["rtc_guidance"]
    assert g["actions"].shape == (2, A)
    assert g["inference_delay"] == 2


def test_rtc_off_sends_no_guidance():
    buf = _buf(rtc=False)
    _prime(buf)
    _pop_n(buf, 5)
    assert "rtc_guidance" not in buf.request(_obs()).parameters.extra


def test_guidance_rows_are_a_copy():
    buf = _buf()
    _prime(buf)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    req.parameters.extra["rtc_guidance"]["actions"][:] = 999.0
    assert buf.pop()[0] == 5.0


# ----- splice ------------------------------------------------------------------------------------


def test_splice_skips_rows_executed_during_inference():
    buf = _buf(s_min=5, d=2)
    _prime(buf, base=0.0)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    _pop_n(buf, 3)  # rows 5, 6, 7 of the old chunk run while the server works
    res = buf.accept(ChunkReply.ok(req, _chunk(100.0)))
    assert res.outcome is AcceptOutcome.SPLICED and res.offset == 3
    assert not buf.in_flight
    assert buf.rows_left == H - 3
    assert buf.pop()[0] == 103.0, "new chunk row 3 lines up with step 8"
    assert buf.step == 9


def test_splice_replaces_instead_of_appending():
    buf = _buf(s_min=5, d=2)
    _prime(buf, base=0.0)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    buf.accept(ChunkReply.ok(req, _chunk(100.0)))
    rows = _pop_n(buf, H)
    assert [r[0] for r in rows] == [100.0 + i for i in range(H)]
    assert buf.pop() is None


def test_trigger_counts_from_new_chunk_start():
    buf = _buf(s_min=5, d=2)
    _prime(buf)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    _pop_n(buf, 2)
    buf.accept(ChunkReply.ok(req, _chunk(100.0)))
    # Two rows of the new chunk already count as executed (they ran during inference).
    _pop_n(buf, 2)
    assert not buf.should_request()
    buf.pop()
    assert buf.should_request()


def test_late_reply_after_starving_splices_at_executed_rows():
    buf = _buf(s_min=5, d=2)
    _prime(buf)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    _pop_n(buf, 5)
    assert buf.pop() is None and buf.pop() is None  # starved: step stays at 10
    res = buf.accept(ChunkReply.ok(req, _chunk(100.0)))
    assert res.offset == 5
    assert buf.pop()[0] == 105.0


def test_accept_copies_the_reply_actions():
    buf = _buf()
    req = buf.request(_obs())
    actions = _chunk(0.0)
    buf.accept(ChunkReply.ok(req, actions))
    actions[:] = 999.0
    assert buf.pop()[0] == 0.0


# ----- failures and bad replies ------------------------------------------------------------------


def test_failed_reply_keeps_plan_and_allows_new_request():
    buf = _buf(s_min=5)
    _prime(buf)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    buf.pop()
    res = buf.accept(ChunkReply.failed(req, "timeout"))
    assert res.outcome is AcceptOutcome.FAILED and res.offset == 1
    assert not buf.in_flight and buf.should_request()
    assert buf.pop()[0] == 6.0


def test_stale_reply_is_ignored():
    buf = _buf()
    req = buf.request(_obs())
    stale = ChunkReply(request_id=req.request_id + 7, actions=_chunk(0.0))
    res = buf.accept(stale)
    assert res.outcome is AcceptOutcome.STALE and res.offset is None
    assert buf.in_flight and buf.rows_left == 0


def test_reply_with_nothing_in_flight_is_stale():
    buf = _buf()
    req = buf.request(_obs())
    buf.accept(ChunkReply.ok(req, _chunk(0.0)))
    assert buf.accept(ChunkReply.ok(req, _chunk(50.0))).outcome is AcceptOutcome.STALE
    assert buf.pop()[0] == 0.0


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros((H - 1, A), dtype=np.float32),
        np.zeros((H,), dtype=np.float32),
        np.zeros((H, A + 1), dtype=np.float32),
        np.full((H, A), np.nan, dtype=np.float32),
        np.full((H, A), "x", dtype=object),
        [[0.0] * A] * H,
    ],
    ids=["short", "1d", "dim-change", "nan", "object", "list"],
)
def test_invalid_reply_keeps_plan(actions):
    buf = _buf()
    _prime(buf)
    _pop_n(buf, 5)
    req = buf.request(_obs())
    res = buf.accept(ChunkReply(request_id=req.request_id, actions=actions))
    assert res.outcome is AcceptOutcome.INVALID and res.offset == 0
    assert not buf.in_flight
    assert buf.pop()[0] == 5.0


def test_reply_entirely_in_the_past_is_invalid():
    buf = _buf(s_min=1, d=0)
    _prime(buf)
    # request() does not enforce the trigger, so asking at once lets a full chunk run.
    req = buf.request(_obs())
    _pop_n(buf, H)
    res = buf.accept(ChunkReply.ok(req, _chunk(100.0)))
    assert res.outcome is AcceptOutcome.INVALID and res.offset == H


# ----- reset ---------------------------------------------------------------------------------------


def test_reset_drops_plan_and_in_flight_and_keeps_ids_unique():
    buf = _buf()
    _prime(buf)
    _pop_n(buf, 5)
    old = buf.request(_obs())
    buf.reset()
    assert buf.step == 0 and buf.rows_left == 0 and not buf.in_flight
    assert buf.accept(ChunkReply.ok(old, _chunk(0.0))).outcome is AcceptOutcome.STALE
    new = buf.request(_obs())
    assert new.request_id > old.request_id
