import pytest

from agents import llm_client


class Clock:
    def __init__(self, monotonic=100.0):
        self.elapsed = monotonic
        self.wall = 1000.0
        self.sleeps = []

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.elapsed += duration
        self.wall += duration


def use_clock(monkeypatch, clock):
    monkeypatch.setattr(llm_client.time, "time", lambda: clock.wall)
    monkeypatch.setattr(llm_client.time, "monotonic", lambda: clock.elapsed)
    monkeypatch.setattr(llm_client.time, "sleep", clock.sleep)


@pytest.mark.parametrize("wall_jump", [-3600.0, 3600.0])
def test_wall_clock_adjustments_do_not_change_request_spacing(monkeypatch, wall_jump):
    clock = Clock()
    use_clock(monkeypatch, clock)
    limiter = llm_client._RateLimiter(60)
    limiter.wait()
    clock.wall += wall_jump
    limiter.wait()
    assert clock.sleeps == [1.0]


def test_first_request_does_not_wait_at_monotonic_epoch(monkeypatch):
    clock = Clock(monotonic=0.0)
    use_clock(monkeypatch, clock)
    limiter = llm_client._RateLimiter(60)
    limiter.wait()
    assert clock.sleeps == []
    clock.elapsed += 2.0
    clock.wall += 2.0
    limiter.wait()
    assert clock.sleeps == []
