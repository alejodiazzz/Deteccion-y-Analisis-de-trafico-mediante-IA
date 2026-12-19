"""Control-room logic, independent of the UI: which alerts still need an operator, and the latest telemetry."""
from collections.abc import Iterable

ALERT_CHANNELS = ("alerta_riesgo", "alerta_critica")
RECIPIENTS = ("Policía de tránsito", "Bomberos", "Urgencias médicas")


def channel(topic: str) -> str:
    return topic.rsplit("/", 1)[-1]


def alert_key(topic: str, payload: dict) -> str:
    """Stable id of one alert: the same message received twice (QoS 1 redelivery) is one alert."""
    return "|".join(str(x) for x in (topic, payload.get("time"), payload.get("frame"), payload.get("kind"),
                                     payload.get("where"), payload.get("track_id")))


def pending_alerts(messages: Iterable[tuple[str, dict]], handled: set[str]) -> list[tuple[str, str, dict]]:
    """(key, topic, payload) of alerts not yet handled, critical first, then newest first.

    An alert is also handled when a `despacho` message for the same node, kind, place and time exists, so a
    second control room (or a restart) does not ask the operator again about something already forwarded."""
    messages = list(messages)
    done = set(handled)
    for topic, p in messages:
        if channel(topic) == "despacho":
            done.add("|".join(str(x) for x in (p.get("city"), p.get("node"), p.get("alert_kind"), p.get("where"),
                                               p.get("alert_time"))))
    seen, out = set(), []
    for topic, p in messages:
        if channel(topic) not in ALERT_CHANNELS:
            continue
        key = alert_key(topic, p)
        sent = "|".join(str(x) for x in (p.get("city"), p.get("node"), p.get("kind"), p.get("where"), p.get("time")))
        if key in seen or key in done or sent in done:
            continue
        seen.add(key)
        out.append((key, topic, p))
    out.sort(key=lambda m: (m[2].get("level", 0), str(m[2].get("time")), m[2].get("frame", 0)), reverse=True)
    return out


def latest_telemetry(messages: Iterable[tuple[str, dict]]) -> dict[str, dict]:
    """Last telemetry payload of each node, keyed 'city/node'."""
    last = {}
    for topic, p in messages:
        if channel(topic) == "telemetria":
            last[f"{p.get('city')}/{p.get('node')}"] = p
    return last
