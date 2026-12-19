"""Behaviour rules that need a track's recent path, not only where it is now: lane weaving and stillness."""
from collections import defaultdict, deque
from collections.abc import Callable, Iterable

from vtia.domain.classes import RoadClass
from vtia.domain.models import Alert, Detection, PointConfig
from vtia.domain.zones import inside

HOLD_S = 0.3        # a lane counts as entered only after being held this long: boxes flicker over lane edges
STILL_TOL = 0.25    # moved less than this fraction of the box height = not moving (scales with perspective)


class BehaviorMonitor:
    """Fed frame by frame with tracked detections; returns the new `lane_weaving` and `stationary` alerts.

    - lane_weaving: a track of a configured class changes between zones marked `lane` at least `min_changes`
      times within `window_s` seconds. The first lane a track enters is not a change.
    - stationary: a track stays inside a zone with `max_still_s`, moving less than STILL_TOL box heights,
      for that long. There is no traffic-light phase: a car waiting at red inside such a zone also fires.
    """

    def __init__(self, config: PointConfig, fps: float, track_class: Callable[[int], RoadClass]):
        self.config, self.fps, self.track_class = config, fps, track_class
        self._lanes = [z for z in config.zones if z.lane]
        self._still_zones = [z for z in config.zones if z.max_still_s is not None]
        self._hold = max(2, round(HOLD_S * fps))
        self._lane: dict[int, str] = {}                          # confirmed lane of each track
        self._candidate: dict[int, tuple[str, int]] = {}         # track -> (lane being entered, frames seen there)
        self._changes: dict[int, deque[int]] = defaultdict(deque)  # track -> frames of its lane changes
        self._ref: dict[tuple[str, int], tuple[float, float, int]] = {}  # (zone, track) -> (x, y, still since)
        self._fired: set[tuple] = set()

    def update(self, frame: int, tracked: Iterable[Detection]) -> list[Alert]:
        alerts = []
        for d in tracked:
            if d.track_id is None:
                continue
            if self.config.weaving and self._lanes:
                alerts += self._weaving(frame, d)
            for z in self._still_zones:
                alerts += self._still(frame, d, z)
        return alerts

    def _weaving(self, frame: int, d: Detection) -> list[Alert]:
        w = self.config.weaving
        here = next((z.name for z in self._lanes if inside(d.anchor, z.polygon)), None)
        if here is None or here == self._lane.get(d.track_id):
            self._candidate.pop(d.track_id, None)
            return []
        name, seen = self._candidate.get(d.track_id, (here, 0))
        seen = seen + 1 if name == here else 1
        self._candidate[d.track_id] = (here, seen)
        if seen < self._hold:
            return []
        previous = self._lane.get(d.track_id)
        self._candidate.pop(d.track_id)
        self._lane[d.track_id] = here
        if previous is None:
            return []
        changes = self._changes[d.track_id]
        changes.append(frame)
        while changes and frame - changes[0] > w.window_s * self.fps:
            changes.popleft()
        road_class = self.track_class(d.track_id)
        key = ("weaving", d.track_id)
        if len(changes) >= w.min_changes and road_class in w.classes and key not in self._fired:
            self._fired.add(key)
            return [Alert(frame, "lane_weaving", here, d.track_id, road_class,
                          f"{len(changes)} lane changes in {w.window_s:g} s")]
        return []

    def _still(self, frame: int, d: Detection, zone) -> list[Alert]:
        key = (zone.name, d.track_id)
        if not inside(d.anchor, zone.polygon):
            self._ref.pop(key, None)
            return []
        x, y = d.anchor
        height = d.box[3] - d.box[1]
        rx, ry, since = self._ref.get(key, (x, y, frame))
        if ((x - rx) ** 2 + (y - ry) ** 2) ** 0.5 > STILL_TOL * height:
            self._ref[key] = (x, y, frame)
            return []
        self._ref[key] = (rx, ry, since)
        seconds = (frame - since + 1) / self.fps
        road_class = self.track_class(d.track_id)
        applies = not zone.still_classes or road_class in zone.still_classes
        if seconds >= zone.max_still_s and applies and ("still", *key) not in self._fired:
            self._fired.add(("still", *key))
            return [Alert(frame, "stationary", zone.name, d.track_id, road_class, f"still for {seconds:.1f} s")]
        return []
