"""Real-time watching: pacing, lag against the source clock and alert latency (fake clock, no model)."""
from dataclasses import replace
from datetime import datetime

from vtia.application.edge_alerts import AlertForwarder
from vtia.application.watch import Paced, WatchStats, watch
from vtia.domain.classes import RoadClass as C
from vtia.domain.models import Detection, Line, PointConfig, Zone

FPS = 10.0


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeDetector:
    """Each frame costs `cost` seconds of the fake clock, like inference would."""
    name = "fake"

    def __init__(self, clock, frames, cost):
        self.clock, self.frames, self.cost = clock, frames, cost

    def detect(self, source):
        for i in range(self.frames):
            self.clock.t += self.cost
            yield [Detection(i, C.CAR, 0.9, (10, 10, 30, 30))]


class PassTracker:
    def track(self, frames, frame_rate):
        for f in frames:
            yield [replace(d, track_id=1) for d in f]


class Bus:
    def __init__(self):
        self.sent = []

    def publish(self, topic, payload, retain=False):
        self.sent.append((topic, payload, retain))


POINT = PointConfig((), (Zone("z", ((0, 0), (100, 0), (100, 100), (0, 100)), forbidden=frozenset({C.CAR})),))


def run(cost, frames=30, **kw):
    clock = FakeClock()
    bus = Bus()
    fw = AlertForwarder(bus, "tunja", "n1")
    analysis, stats = watch("x", FakeDetector(clock, frames, cost), PassTracker(), POINT, FPS, fw,
                            start=datetime(2026, 1, 1), clock=clock, sleep=clock.sleep, **kw)
    return analysis, stats, bus


def test_fast_node_waits_for_the_camera_and_keeps_up():
    _, stats, _ = run(cost=0.02)  # 20 ms per frame against a 100 ms frame period
    assert stats.keeps_up
    assert max(stats.lags) < 0.05
    assert abs(stats.achieved_fps - FPS) < 1.0  # paced by the source, not by the model


def test_slow_node_falls_behind_and_the_lag_grows():
    _, stats, _ = run(cost=0.25)  # 250 ms per frame against 100 ms: 150 ms more lag each frame
    assert not stats.keeps_up
    assert stats.lags[-1] > stats.lags[10] > stats.lags[1]
    assert stats.achieved_fps < FPS * 0.5
    assert "DOES NOT keep up" in "\n".join(stats.lines())


def test_max_seconds_stops_by_source_time():
    analysis, stats, _ = run(cost=0.01, frames=300, max_seconds=2.0)
    assert analysis.frames == 20  # 2 s at 10 fps


def test_alert_latency_is_measured_and_alerts_are_published():
    _, stats, bus = run(cost=0.02, frames=40)
    alerts = [m for m in bus.sent if "alerta" in m[0]]
    assert alerts and len(stats.alert_latencies) >= len(alerts)
    assert all(0 <= x < 0.2 for x in stats.alert_latencies)


def test_retained_telemetry_is_published_periodically():
    _, _, bus = run(cost=0.02, frames=60, telemetry_every=2.0)  # 6 s of source time
    tele = [m for m in bus.sent if m[0].endswith("telemetria")]
    assert 2 <= len(tele) <= 4 and all(m[2] for m in tele)  # retained


def test_without_pacing_a_file_is_read_as_fast_as_possible():
    clock = FakeClock()
    paced = Paced(FakeDetector(clock, 10, 0.01), FPS, realtime=False, clock=clock, sleep=clock.sleep)
    list(paced.detect("x"))
    assert clock.t - 100.0 < 0.2  # no sleeping: 10 frames * 10 ms


def test_stats_without_alerts_say_so():
    s = WatchStats(10, 10.0, 1.0, [0.0] * 10)
    assert "no alerts fired" in s.lines()[-1] and s.keeps_up
