"""Edge-node messages: what a node tells the control room, and on which MQTT topic.

Topic scheme (city/node/<channel>):
    telemetria       level 1  periodic counts, no human action needed
    alerta_riesgo    level 2  risk or citizen-security warning
    alerta_critica   level 3  emergency: collision heuristic (blocked road is not detected)
    despacho         operator -> dispatch decision on an alert (published by the control room)
"""
from collections import Counter
from collections.abc import Iterable
from datetime import datetime

from vtia.domain.models import Alert, CrossingEvent
from vtia.domain.timeline import clock

SCHEMA = 1
LEVEL_TELEMETRY, LEVEL_RISK, LEVEL_CRITICAL = 1, 2, 3
CHANNEL = {LEVEL_TELEMETRY: "telemetria", LEVEL_RISK: "alerta_riesgo", LEVEL_CRITICAL: "alerta_critica"}
DISPATCH = "despacho"

# Every rule is a risk warning (level 2) except the collision heuristic, which is the only level 3.
ALERT_LEVEL = {"wrong_way": LEVEL_RISK, "restricted_hours": LEVEL_RISK, "forbidden_in_zone": LEVEL_RISK,
               "long_dwell": LEVEL_RISK, "crowding": LEVEL_RISK, "lane_weaving": LEVEL_RISK,
               "stationary": LEVEL_RISK, "collision": LEVEL_CRITICAL}


def topic(city: str, node: str, channel: str) -> str:
    for part in (city, node):
        if not part or any(c in part for c in "/+#"):
            raise ValueError(f"invalid MQTT topic segment: {part!r}")
    return f"{city}/{node}/{channel}"


def alert_message(city: str, node: str, alert: Alert, fps: float, start: datetime | None) -> tuple[str, dict]:
    """(topic, JSON-ready payload) for one alert. `time` is wall-clock if the video start is known, else null."""
    level = ALERT_LEVEL.get(alert.kind, LEVEL_RISK)
    when = clock(start, alert.frame, fps).isoformat(timespec="seconds") if start else None
    payload = {"schema": SCHEMA, "city": city, "node": node, "level": level, "kind": alert.kind,
               "where": alert.where, "track_id": alert.track_id, "road_class": alert.road_class,
               "detail": alert.detail, "frame": alert.frame, "video_s": round(alert.frame / fps, 2), "time": when}
    return topic(city, node, CHANNEL[level]), payload


def telemetry_message(city: str, node: str, events: Iterable[CrossingEvent], frames: int, fps: float,
                      start: datetime | None) -> tuple[str, dict]:
    by_class = Counter(e.road_class for e in events)
    payload = {"schema": SCHEMA, "city": city, "node": node, "level": LEVEL_TELEMETRY,
               "crossings_by_class": dict(by_class), "crossings": sum(by_class.values()),
               "window_s": round(frames / fps, 1), "time": start.isoformat(timespec="seconds") if start else None}
    return topic(city, node, CHANNEL[LEVEL_TELEMETRY]), payload


def dispatch_message(alert: dict, recipients: list[str], operator: str) -> tuple[str, dict]:
    """Operator's decision to forward an alert received from the node. `alert` is the payload as received."""
    payload = {"schema": SCHEMA, "city": alert["city"], "node": alert["node"], "alert_level": alert["level"],
               "alert_kind": alert["kind"], "where": alert["where"], "alert_time": alert.get("time"),
               "recipients": recipients, "operator": operator}
    return topic(alert["city"], alert["node"], DISPATCH), payload
