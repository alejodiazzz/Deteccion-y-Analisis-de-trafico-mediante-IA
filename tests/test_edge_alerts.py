from datetime import datetime

import pytest

from vtia.application.control_room import latest_telemetry, pending_alerts
from vtia.application.edge_alerts import AlertForwarder
from vtia.application.process_video import VideoAnalysis
from vtia.domain.edge_events import alert_message, dispatch_message, telemetry_message, topic
from vtia.domain.models import Alert, CrossingEvent

START = datetime(2026, 11, 2, 7, 0, 0)


def alert(frame=250, kind="wrong_way", where="norte", track=7, cls="motorcycle"):
    return Alert(frame, kind, where, track, cls, "crossed out")


class FakePublisher:
    def __init__(self, fail=False):
        self.sent, self.fail = [], fail

    def publish(self, topic, payload, retain=False):
        if self.fail:
            raise TimeoutError("no broker")
        self.sent.append((topic, payload, retain))


def test_alert_message_has_topic_level_and_wall_clock_time():
    t, p = alert_message("tunja", "nodo01", alert(frame=250), fps=25, start=START)
    assert t == "tunja/nodo01/alerta_riesgo"
    assert p["level"] == 2 and p["video_s"] == 10.0 and p["time"] == "2026-11-02T07:00:10"
    assert p["kind"] == "wrong_way" and p["track_id"] == 7 and p["road_class"] == "motorcycle"


def test_alert_without_known_start_has_null_time():
    assert alert_message("tunja", "nodo01", alert(), 25, None)[1]["time"] is None


@pytest.mark.parametrize("bad", ["", "a/b", "a+b", "#"])
def test_topic_rejects_wildcards_and_separators(bad):
    with pytest.raises(ValueError):
        topic(bad, "nodo01", "telemetria")


def test_telemetry_counts_crossings_by_class():
    events = [CrossingEvent(1, 1, "car", "norte", "in"), CrossingEvent(2, 2, "car", "norte", "in"),
              CrossingEvent(3, 3, "bus", "norte", "out")]
    t, p = telemetry_message("tunja", "nodo01", events, frames=500, fps=25, start=START)
    assert t == "tunja/nodo01/telemetria"
    assert p["crossings_by_class"] == {"car": 2, "bus": 1} and p["crossings"] == 3 and p["window_s"] == 20.0


def test_forwarder_publishes_and_survives_a_dead_broker():
    ok, dead = FakePublisher(), FakePublisher(fail=True)
    AlertForwarder(ok, "tunja", "nodo01")(alert(), 25, START)
    assert [m[0] for m in ok.sent] == ["tunja/nodo01/alerta_riesgo"]
    f = AlertForwarder(dead, "tunja", "nodo01")
    f(alert(), 25, START)  # must not raise: the analysis goes on
    assert (f.sent, f.failed) == (0, 1)


def test_forwarder_telemetry_is_retained():
    pub = FakePublisher()
    analysis = VideoAnalysis([], [], [], frames=100, fps=25, start=START, tracks=0, mean_confidence=0.0)
    AlertForwarder(pub, "tunja", "nodo01").telemetry(analysis)
    assert pub.sent[0][0] == "tunja/nodo01/telemetria" and pub.sent[0][2] is True


def _msgs(*alerts):
    return [alert_message("tunja", "nodo01", a, 25, START) for a in alerts]


def test_pending_dedups_redelivery_and_sorts_newest_first():
    a1, a2 = alert(frame=100), alert(frame=500, kind="crowding", where="cruce", track=None)
    pending = pending_alerts(_msgs(a1, a2, a1), set())
    assert [p["frame"] for _, _, p in pending] == [500, 100]


def test_critical_goes_before_newer_risk():
    risk = alert_message("tunja", "nodo01", alert(frame=900), 25, START)
    critical = ("tunja/nodo01/alerta_critica", {**risk[1], "level": 3, "frame": 10, "time": "2026-11-02T06:59:00"})
    assert pending_alerts([risk, critical], set())[0][2]["level"] == 3


def test_handled_alert_leaves_the_list():
    messages = _msgs(alert(frame=100), alert(frame=200))
    key = pending_alerts(messages, set())[0][0]
    assert len(pending_alerts(messages, {key})) == 1


def test_dispatch_message_marks_that_alert_as_handled_for_any_control_room():
    a = alert()
    messages = _msgs(a)
    t, p = dispatch_message(messages[0][1], ["Bomberos"], "operador01")
    assert t == "tunja/nodo01/despacho" and p["recipients"] == ["Bomberos"]
    assert pending_alerts(messages + [(t, p)], set()) == []


def test_latest_telemetry_keeps_the_last_per_node():
    old = telemetry_message("tunja", "nodo01", [], 25, 25, START)
    new = telemetry_message("tunja", "nodo01", [CrossingEvent(1, 1, "car", "n", "in")], 50, 25, START)
    assert latest_telemetry([old, new])["tunja/nodo01"]["crossings"] == 1


def test_cli_passes_mqtt_credentials_without_the_password_in_argv(monkeypatch, tmp_path):
    """The password only travels through the environment, and the user/TLS flags reach the publisher."""
    import sys
    import types

    from vtia import cli

    seen = {}

    class FakePublisher:
        def __init__(self, host, port, **kw):
            seen.update(host=host, port=port, **kw)

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "vtia.adapters.mqtt_bus", types.SimpleNamespace(MqttPublisher=FakePublisher))
    monkeypatch.setenv("VTIA_MQTT_PASSWORD", "secreto")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr("vtia.compose.analyze_file", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError, match="stop"):
        cli.main(["count", str(video), "--point", "p.yaml", "--mqtt", "broker:8883", "--mqtt-user", "nodo",
                  "--mqtt-tls"])
    assert seen["host"] == "broker" and seen["port"] == 8883
    assert seen["username"] == "nodo" and seen["password"] == "secreto" and seen["tls"] is True
