import sys
import threading
from unittest import mock

import cv2
import numpy as np
import pytest

sys.modules["dearpygui"] = mock.MagicMock()
sys.modules["dearpygui.dearpygui"] = mock.MagicMock()

import node.InputNode.node_youtube as youtube


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class StopEvent:
    def __init__(self, clock, node):
        self.clock = clock
        self.node = node
        self.stopped = False
        self.published = []

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def wait(self, delay):
        if self.node._pending_frame is not None:
            self.published.append(self.node._pending_frame)
            self.node._pending_frame = None
        self.clock.now += delay
        return self.stopped


class Capture:
    def __init__(self, fps, count, clock, stop, stall_at=None):
        self.fps = fps
        self.count = count
        self.clock = clock
        self.stop = stop
        self.stall_at = stall_at
        self.read_times = []
        self.released = False

    def get(self, prop):
        assert prop == cv2.CAP_PROP_FPS
        return self.fps

    def read(self):
        if len(self.read_times) == self.count:
            self.stop.set()
            return False, None
        self.read_times.append(self.clock.now)
        if len(self.read_times) == self.stall_at:
            self.clock.now += 0.3
        return True, np.zeros((2, 2, 3), dtype=np.uint8)

    def release(self):
        self.released = True


@pytest.mark.parametrize("fps", [25, 30, 60])
def test_source_pacing_and_output_interval(monkeypatch, fps):
    clock = Clock()
    monkeypatch.setattr(youtube.time, "monotonic", clock.monotonic)
    node = youtube.YoutubeNode()
    node._frame_interval = 0.033
    stop = StopEvent(clock, node)
    cap = Capture(fps, fps * 2, clock, stop)

    node._reader_loop(cap, stop)

    assert cap.released
    assert cap.read_times[-1] == pytest.approx((fps * 2 - 1) / fps)
    assert stop.published[-1][1] == fps * 2
    assert stop.published[-1][2] == pytest.approx(2.0)
    if fps == 60:
        assert 60 <= len(stop.published) <= 61
    else:
        assert len(stop.published) == fps * 2


def test_default_interval_keeps_60_fps(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(youtube.time, "monotonic", clock.monotonic)
    node = youtube.YoutubeNode()
    stop = StopEvent(clock, node)
    cap = Capture(60, 120, clock, stop)

    node._reader_loop(cap, stop)

    assert len(stop.published) == 120


def test_reader_does_not_burst_after_stall(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(youtube.time, "monotonic", clock.monotonic)
    node = youtube.YoutubeNode()
    stop = StopEvent(clock, node)
    cap = Capture(30, 45, clock, stop, stall_at=10)

    node._reader_loop(cap, stop)

    assert cap.read_times[10] - cap.read_times[9] == pytest.approx(0.3 + 1 / 30)
    assert cap.read_times[11] - cap.read_times[10] == pytest.approx(1 / 30)


@pytest.mark.parametrize("fps", [0, float("nan"), float("inf")])
def test_invalid_source_fps_falls_back_to_30(monkeypatch, fps, capsys):
    clock = Clock()
    monkeypatch.setattr(youtube.time, "monotonic", clock.monotonic)
    node = youtube.YoutubeNode()
    stop = StopEvent(clock, node)
    cap = Capture(fps, 31, clock, stop)

    node._reader_loop(cap, stop)

    assert cap.read_times[-1] == pytest.approx(1.0)
    assert "30 i/s" in capsys.readouterr().out


def test_latest_frame_preserves_source_timestamp(monkeypatch):
    node = youtube.YoutubeNode()
    node.is_streaming = True
    node._pending_frame = (np.zeros((2, 2, 3), dtype=np.uint8), 60, 2.0)
    monkeypatch.setattr(youtube, "dpg_get_value", lambda tag: 100)
    monkeypatch.setattr(youtube, "dpg_set_value", lambda *args: None)

    result = node.update(1, [], {}, {}, {})
    assert result["timestamp"] == 2.0
    assert result["json"]["_frame_packet"]["frame_index"] == 60
    assert result["json"]["_frame_packet"]["pts_ms"] == 2000.0

    node._release_capture()
    assert node.update(1, [], {}, {}, {})["image"] is None


def test_stopped_reader_cannot_publish_after_restart():
    node = youtube.YoutubeNode()
    started = threading.Event()
    unblock = threading.Event()

    class StalledCapture:
        def get(self, prop):
            return 30

        def read(self):
            started.set()
            unblock.wait(5)
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def release(self):
            pass

    cap = StalledCapture()
    node.cap = cap
    node._start_reader(cap)
    reader = node._reader_thread
    try:
        assert started.wait(5)
        node._release_capture()
        unblock.set()
        reader.join(5)
        assert not reader.is_alive()
        assert node._pending_frame is None
    finally:
        unblock.set()
