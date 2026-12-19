"""Use case: watch a stream (or a file played at real speed) as an edge node would, and measure whether it keeps up.

Offline analysis only says how many frames per second the machine can do. A node has to keep up with its
camera: if processing is slower than the source, a backlog builds and alerts arrive later and later. This
module measures that: per-frame lag behind the source clock, and capture-to-publish latency of each alert.
"""
import statistics
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from vtia.application.edge_alerts import AlertForwarder
from vtia.application.ports import Detector, Tracker
from vtia.application.process_video import VideoAnalysis, process_video
from vtia.domain.edge_events import telemetry_message
from vtia.domain.models import PointConfig


class Paced:
    """Detector decorator: hands frames over at the source's pace and records when each one was done.

    Frame i is *due* at `first + i / fps`, where `first` is when frame 0 was done (model warm-up is not
    counted). With `realtime`, frame i is not even requested before it is due, as a camera would deliver it;
    when processing is slower, the frame is requested late and the lag grows. Stops after `max_seconds`.
    """

    def __init__(self, inner: Detector, fps: float, realtime: bool = True, max_seconds: float | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.inner, self.fps, self.realtime, self.max_seconds = inner, fps, realtime, max_seconds
        self.clock, self.sleep = clock, sleep
        self.name = inner.name
        self.first: float | None = None
        self.done: list[float] = []  # wall-clock when each frame's detections were ready

    def due(self, frame: int) -> float:
        return (self.first if self.first is not None else self.clock()) + frame / self.fps

    def lag(self, frame: int) -> float:
        """Seconds the node is behind the source at `frame` (0 when it waited for the camera)."""
        return max(0.0, self.done[frame] - self.due(frame))

    def detect(self, source: Path | str) -> Iterator[list]:
        frames = iter(self.inner.detect(source))  # type: ignore[arg-type]
        i = 0
        while True:
            if self.first is not None:
                if self.max_seconds is not None and i / self.fps >= self.max_seconds:
                    return
                if self.realtime:
                    wait = self.due(i) - self.clock()
                    if wait > 0:
                        self.sleep(wait)
            try:
                dets = next(frames)
            except StopIteration:
                return
            self.done.append(self.clock())
            if self.first is None:
                self.first = self.done[0]
            i += 1
            yield dets


@dataclass
class WatchStats:
    frames: int
    source_fps: float
    wall_s: float
    lags: list[float]                 # per frame, seconds behind the source
    alert_latencies: list[float] = field(default_factory=list)  # capture-to-publish, per alert (seconds)
    alerts_failed: int = 0

    @property
    def achieved_fps(self) -> float:
        return self.frames / self.wall_s if self.wall_s else 0.0

    @property
    def keeps_up(self) -> bool:
        """True when the backlog at the end is under a second: it would not grow without limit."""
        return bool(self.lags) and self.lags[-1] < 1.0

    def percentile(self, values: list[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]

    def lines(self) -> list[str]:
        out = [f"{self.frames} frames in {self.wall_s:.1f} s: {self.achieved_fps:.1f} fps processed "
               f"for a {self.source_fps:.1f} fps source",
               f"lag behind the source: median {statistics.median(self.lags) if self.lags else 0:.2f} s, "
               f"p95 {self.percentile(self.lags, 0.95):.2f} s, max {max(self.lags, default=0):.2f} s, "
               f"at the end {self.lags[-1] if self.lags else 0:.2f} s",
               "keeps up with the source" if self.keeps_up else
               "DOES NOT keep up: the backlog grows (use a lighter model, lower imgsz or skip frames)"]
        if self.alert_latencies:
            out.append(f"{len(self.alert_latencies)} alerts, capture-to-publish: "
                       f"median {statistics.median(self.alert_latencies):.2f} s, "
                       f"max {max(self.alert_latencies):.2f} s (rule confirmation holds, e.g. 1 s for a collision, "
                       f"are not included)")
        else:
            out.append("no alerts fired")
        return out


def watch(source: Path | str, detector: Detector, tracker: Tracker, point: PointConfig, fps: float,
          forwarder: AlertForwarder | None = None, *, realtime: bool = True, max_seconds: float | None = None,
          telemetry_every: float = 10.0, start: datetime | None = None,
          clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep
          ) -> tuple[VideoAnalysis, WatchStats]:
    """Runs the analysis frame by frame at the source's pace, forwarding alerts as they fire and a retained
    telemetry summary every `telemetry_every` seconds. Returns the analysis and the timing statistics."""
    start = start or datetime.now()
    paced = Paced(detector, fps, realtime, max_seconds, clock, sleep)
    events: list = []
    latencies: list[float] = []
    last_telemetry = [None]  # wall-clock of the last summary

    def on_frame(i, tracked, crossings, alerts):
        events.extend(crossings)
        now = clock()
        for alert in alerts:
            if forwarder:
                forwarder(alert, fps, start)
            latencies.append(clock() - paced.due(i))
        if forwarder and (last_telemetry[0] is None or now - last_telemetry[0] >= telemetry_every):
            last_telemetry[0] = now
            try:
                topic, payload = telemetry_message(forwarder.city, forwarder.node, events, i + 1, fps, start)
                forwarder.publisher.publish(topic, payload, retain=True)
            except Exception:
                forwarder.failed += 1

    began = clock()
    analysis = process_video(source, paced, tracker, point, fps, start, on_frame)  # type: ignore[arg-type]
    wall = clock() - (paced.first if paced.first is not None else began)  # warm-up excluded
    lags = [paced.lag(i) for i in range(len(paced.done))]
    return analysis, WatchStats(analysis.frames, fps, wall, lags, latencies, forwarder.failed if forwarder else 0)
