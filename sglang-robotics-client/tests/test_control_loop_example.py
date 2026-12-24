# SPDX-License-Identifier: Apache-2.0
"""examples/control_loop.py runs end to end against a fake client: splices, survives a failure, shuts down."""

from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path

import numpy as np

from sglang_robotics_client import ActionResult, PolicyMetadata

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "control_loop.py"
_HORIZON = 10
_ACTION_DIM = 7


def _load_example():
    spec = importlib.util.spec_from_file_location("control_loop_example", _EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeClient:
    """Stands in for HttpActionClient; the ``fail_on``-th generate() call (1-based) raises."""

    instances: list[_FakeClient] = []
    fail_on = 0

    def __init__(self, base_url: str, *, timeout: float | None = None) -> None:
        self.calls: list = []
        self.threads: set[str] = set()
        _FakeClient.instances.append(self)

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *exc) -> None:
        pass

    def metadata(self) -> PolicyMetadata:
        return PolicyMetadata.from_payload(
            {
                "model": "pi05_fake",
                "model_path": "/fake",
                "policy_family": "pi05",
                "input": {
                    "image_keys": ["base_0_rgb", "left_wrist_0_rgb"],
                    "image_size": [8, 8],
                    "state_dim": 4,
                },
                "output": {
                    "action_horizon": _HORIZON,
                    "action_dim": _ACTION_DIM,
                    "padded_action_dim": 32,
                },
                "defaults": {"num_inference_steps": 10},
                "capabilities": {
                    "realtime_websocket": False,
                    "openpi_websocket": False,
                    "cuda_graph": False,
                    "exact_prefix_cache": False,
                },
            }
        )

    def generate(self, observation, *, parameters) -> ActionResult:
        self.calls.append(parameters)
        self.threads.add(threading.current_thread().name)
        time.sleep(0.01)  # ~2 rows at 200 Hz
        if len(self.calls) == self.fail_on:
            raise TimeoutError("fake timeout")
        return ActionResult(
            actions=np.zeros((_HORIZON, _ACTION_DIM), dtype=np.float32),
            request_id=None,
        )


def test_control_loop_example_runs_and_shuts_down(monkeypatch, caplog):
    example = _load_example()
    _FakeClient.instances.clear()
    monkeypatch.setattr(_FakeClient, "fail_on", 4)  # the loop's second request
    monkeypatch.setattr(example, "HttpActionClient", _FakeClient)
    caplog.set_level("INFO", logger="control_loop")

    rc = example.main(
        ["--ticks", "60", "--hz", "200", "--s-min", "5", "--inference-delay", "3"]
        + ["--warmup", "2"]
    )

    assert rc == 0
    assert not any(t.name == "worker" for t in threading.enumerate())
    client = _FakeClient.instances[0]
    # Warm-up runs on the main thread, before the worker, and warms the guided path too.
    assert client.threads == {"MainThread", "worker"}
    warmup, loop = client.calls[:2], client.calls[2:]
    assert "rtc_guidance" not in warmup[0].extra
    assert "rtc_guidance" in warmup[1].extra
    # The loop starts from an empty buffer: its first request has nothing to guide with.
    assert "rtc_guidance" not in loop[0].extra
    guided = [p.extra["rtc_guidance"] for p in loop[1:]]
    assert guided and all(g["inference_delay"] <= len(g["actions"]) for g in guided)
    text = caplog.text
    assert "FAILED" in text and "SPLICED" in text
    assert "summary:" in text


def test_default_config_satisfies_rtc_bound():
    example = _load_example()
    meta = _FakeClient("x").metadata()
    cfg = example.build_config(example.parse_args([]), meta)
    assert cfg.inference_delay <= cfg.action_horizon - cfg.s_min


def test_bad_overrides_are_rejected(monkeypatch):
    example = _load_example()
    monkeypatch.setattr(example, "HttpActionClient", _FakeClient)
    # H=10, s_min=8 leaves room for d <= 2 only.
    assert example.main(["--ticks", "1", "--s-min", "8", "--inference-delay", "5"]) == 2


def test_failed_warmup_does_not_start_the_loop(monkeypatch):
    example = _load_example()
    _FakeClient.instances.clear()
    monkeypatch.setattr(_FakeClient, "fail_on", 1)
    monkeypatch.setattr(example, "HttpActionClient", _FakeClient)

    assert example.main(["--ticks", "50", "--warmup", "2"]) == 1
    assert len(_FakeClient.instances[0].calls) == 1
