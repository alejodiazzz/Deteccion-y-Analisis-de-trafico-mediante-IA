"""Image-plane kinematics for fixed cameras. No physical speed calibration."""

from collections import deque
from dataclasses import dataclass
from math import atan2, degrees, hypot
from statistics import median
from vtia.domain.models import Box
from vtia.domain.evaluation import iou


@dataclass(frozen=True)
class Sample:
    time: float
    box: Box

    @property
    def anchor(self):
        a, _, b, c = self.box
        return (a + b) / 2, c


@dataclass(frozen=True)
class Motion:
    track_id: int
    vehicle: str
    time: float
    box: Box
    speed_px_s: float
    speed_h_s: float
    previous_h_s: float
    deceleration_h_s2: float
    turn_deg: float | None
    braking: bool
    abrupt_turn: bool
    segment: int = 1


def velocity(a, b):
    dt = b.time - a.time
    x, y = a.anchor
    r, s = b.anchor
    return (r - x) / dt, (s - y) / dt


class Kinematics:
    def __init__(self, hz):
        self.paths = {}
        self.classes = {}
        self.segments = {}
        self.max_gap = max(0.35, 1.55 / hz)

    def add(self, track_id, vehicle, time, box):
        self.segments.setdefault(track_id, 1)
        path = self.paths.setdefault(track_id, deque())
        if path and time <= path[-1].time:
            raise ValueError("Unordered vehicle samples")
        if path:
            prior = path[-1].box
            size_jump = any(
                max(a, b) > 1.65 * min(a, b)
                for a, b in (
                    (prior[2] - prior[0], box[2] - box[0]),
                    (prior[3] - prior[1], box[3] - box[1]),
                )
            )
            if (
                time - path[-1].time > self.max_gap
                or self.classes[track_id] != vehicle
                or size_jump
            ):
                path.clear()
                self.segments[track_id] += 1
        self.classes[track_id] = vehicle
        path.append(Sample(time, box))
        while time - path[0].time > 3:
            path.popleft()
        if len(path) < 5:
            return None
        # Two disjoint intervals, each with at least two observed steps.
        seq = list(path)
        mid = min(
            range(2, len(seq) - 2), key=lambda i: abs(seq[i].time - (time - 0.55))
        )
        if time - seq[mid].time < 0.4:
            return None
        first = min(
            range(mid - 1), key=lambda i: abs(seq[i].time - (seq[mid].time - 0.55))
        )
        a, b, c = seq[first], seq[mid], seq[-1]
        if b.time - a.time < 0.4:
            return None
        heights = [p.box[3] - p.box[1] for p in seq[first:]]
        if min(heights) < 12 or max(heights) > 2 * min(heights):
            return None
        scale = median(heights)
        u, v = velocity(a, b), velocity(b, c)
        before, now = hypot(*u) / scale, hypot(*v) / scale
        decel = (before - now) / ((time - a.time) / 2)
        angle = None
        if min(before, now) >= 0.35:
            angle = degrees(
                atan2(abs(u[0] * v[1] - u[1] * v[0]), u[0] * v[0] + u[1] * v[1])
            )
        braking = before >= 1 and now <= 0.35 * before and decel >= 1.2
        turn = angle is not None and angle >= 55 and before >= 0.8
        return Motion(
            track_id,
            vehicle,
            time,
            box,
            hypot(*v),
            now,
            before,
            decel,
            angle,
            braking,
            turn,
            self.segments[track_id],
        )


def associate(observations, motions):
    """Avoid crediting one trajectory to two distinct scene boxes."""
    pairs = sorted(
        (
            (iou(o.box, m.box), i, j)
            for i, o in enumerate(observations)
            for j, m in enumerate(motions)
        ),
        reverse=True,
    )
    used = set()
    for overlap, i, j in pairs:
        if overlap < 0.3:
            break
        if observations[i].motion is None and j not in used:
            observations[i].motion = motions[j]
            used.add(j)
