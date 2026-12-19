"""Use case: forward a node's alerts and a final telemetry summary to a message bus."""
from datetime import datetime
from typing import Protocol

from vtia.application.process_video import VideoAnalysis
from vtia.domain.edge_events import alert_message, telemetry_message
from vtia.domain.models import Alert


class Publisher(Protocol):
    def publish(self, topic: str, payload: dict, retain: bool = False) -> None: ...


class AlertForwarder:
    """Publishes each alert as it fires. A failed publish is counted, never raised: the analysis must go on."""

    def __init__(self, publisher: Publisher, city: str, node: str):
        self.publisher, self.city, self.node = publisher, city, node
        self.sent = 0
        self.failed = 0

    def __call__(self, alert: Alert, fps: float, start: datetime | None) -> None:
        topic, payload = alert_message(self.city, self.node, alert, fps, start)
        try:
            self.publisher.publish(topic, payload)
            self.sent += 1
        except Exception:
            self.failed += 1

    def telemetry(self, analysis: VideoAnalysis) -> None:
        topic, payload = telemetry_message(self.city, self.node, analysis.events, analysis.frames, analysis.fps,
                                           analysis.start)
        self.publisher.publish(topic, payload, retain=True)  # latest summary is what a new control room needs
