"""Collision heuristic (level 3): two tracked objects touch and the faster one stops dead.

This is a rule of thumb on trajectories, not a trained accident detector, for experimental use only. Occlusion (one box passing in front of another) must not fire: both keep moving. So
boxes overlapping is only the first condition; the second is a sudden stop of the faster object.
"""
from math import hypot
from collections import deque
from collections.abc import Iterable

from vtia.domain.models import Alert, Box, Collision, Detection

HISTORY_S = 4.0
PRE_WINDOW_S = 1.0   # speed is measured over this long before the contact starts
GAP_FRAMES = 3       # frames without overlap before a contact is considered over


FOOTPRINT = 0.35  # bottom fraction of a box that is compared: where the object touches the ground


def footprint(b: Box) -> Box:
    return b[0], b[3] - FOOTPRINT * (b[3] - b[1]), b[2], b[3]


def overlap(a: Box, b: Box) -> float:
    """Intersection area over the area of the smaller box (1.0 = one box inside the other)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small if small > 0 else 0.0


class CollisionMonitor:
    def __init__(self, params: Collision, fps: float):
        self.p, self.fps = params, fps
        self._paths: dict[int, deque[tuple[int, float, float, float]]] = {}  # track -> (frame, x, y, box height)
        self._contacts: dict[tuple[int, int], dict] = {}
        self._fired: set[tuple[int, int]] = set()

    def update(self, frame: int, tracked: Iterable[Detection]) -> list[Alert]:
        dets = [d for d in tracked if d.track_id is not None]
        for d in dets:
            x, y = d.anchor
            path = self._paths.setdefault(d.track_id, deque())
            path.append((frame, x, y, max(d.box[3] - d.box[1], 1.0)))
            while path and frame - path[0][0] > max(HISTORY_S, self.p.contact_s + 2) * self.fps:
                path.popleft()

        touching = set()
        for i, a in enumerate(dets):
            for b in dets[i + 1:]:
                if overlap(footprint(a.box), footprint(b.box)) >= self.p.min_overlap:  # not the whole box: in an
                    # oblique view the upper bodies of vehicles in different lanes overlap without touching
                    key = tuple(sorted((a.track_id, b.track_id)))
                    touching.add(key)
                    contact = self._contacts.get(key)
                    if contact is None:
                        contact = self._contacts[key] = {"start": frame, "pre": {t: self._speed(t, frame - PRE_WINDOW_S * self.fps, frame)
                                                                                  for t in key}, "seen": frame}
                    contact["seen"] = frame
        for key in [k for k, c in self._contacts.items() if k not in touching and frame - c["seen"] > GAP_FRAMES]:
            del self._contacts[key]

        alerts = []
        by_track = {d.track_id: d for d in dets}
        for key, c in self._contacts.items():
            if key in self._fired or key not in touching:
                continue
            elapsed = (frame - c["start"]) / self.fps
            if elapsed < self.p.contact_s or elapsed > self.p.contact_s + max(0.2, 1 / self.fps):
                continue
            if not self._approaching(key, c["start"]):
                continue
            known = {t: v for t, v in c["pre"].items() if v is not None}
            if not known:
                continue
            fast = max(known, key=known.get)
            now = self._speed(fast, frame - self.p.contact_s * self.fps, frame)
            if known[fast] >= self.p.min_speed and now is not None and now <= self.p.decel_frac * known[fast]:
                self._fired.add(key)
                other = key[0] if key[1] == fast else key[1]
                d = by_track.get(fast)
                alerts.append(Alert(frame, "collision", f"tracks {key[0]}-{key[1]}", fast, d.road_class if d else None,
                                    f"track {fast} went from {known[fast]:.1f} to {now:.1f} box heights/s "
                                    f"on touching track {other}"))
        return alerts

    def _approaching(self, key: tuple[int, int], start: int) -> bool:
        """Require a closing gap before contact, measured on synchronized observations."""
        begin = start - PRE_WINDOW_S * self.fps
        a, b = (
            {f: (x, y, h) for f, x, y, h in self._paths[t] if begin <= f <= start}
            for t in key
        )
        common = a.keys() & b.keys()
        if start not in common:
            return False
        first = min(common)
        if start - first < 0.25 * self.fps:
            return False

        def gap(f):
            return hypot(a[f][0] - b[f][0], a[f][1] - b[f][1])

        return gap(first) - gap(start) >= 0.25 * min(a[start][2], b[start][2])

    def _speed(self, track: int, f0: float, f1: float) -> float | None:
        """Box heights per second between the samples nearest f0 and f1; None if the path is too short."""
        path = [p for p in self._paths.get(track, ()) if f0 <= p[0] <= f1]
        if len(path) < 2 or path[-1][0] - path[0][0] < 0.5 * (f1 - f0):
            return None
        (fa, xa, ya, ha), (fb, xb, yb, hb) = path[0], path[-1]
        return ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5 / ((ha + hb) / 2) / ((fb - fa) / self.fps)
