"""Temporal and spatial confirmation for fixed cameras. No dispatch side effects."""

from dataclasses import dataclass, field
from math import hypot
from statistics import median
from vtia.domain.evaluation import iou
from vtia.domain.models import Box
from vtia.domain.vehicle_motion import Motion, associate


@dataclass(frozen=True)
class Signal:
    task: str
    score: float
    box: Box


@dataclass
class Observation:
    time: float
    box: Box
    scores: dict[str, float]
    motion: Motion | None = None


@dataclass
class Incident:
    id: int
    start: float
    confirmed: float
    last: float
    box: Box
    evidence: str
    tasks: list[str]
    peaks: dict[str, float]
    segments: int = 1
    motion: Motion | None = None


def fuse(time, signals):
    """One vote per task and region per sampled frame."""
    result = []
    for s in sorted(
        signals, key=lambda x: (x.task == "accident", x.score), reverse=True
    ):
        best = max(result, key=lambda o: iou(o.box, s.box), default=None)
        if best and iou(best.box, s.box) >= 0.5:
            best.scores.setdefault(s.task, s.score)
        else:
            result.append(Observation(time, s.box, {s.task: s.score}))
    return result


def stable(a, b):
    ax, ay, ar, ab = a
    bx, by, br, bb = b
    displacement = hypot(ax + ar - bx - br, ay + ab - by - bb) / 2
    return iou(a, b) >= 0.45 and displacement <= 0.25 * min(ar - ax, ab - ay)


@dataclass
class Track:
    history: list[Observation] = field(default_factory=list)
    incident: Incident | None = None

    def linked(self):
        current = self.history[-1].motion
        if current is None:
            return []
        recent = []
        for obs in reversed(self.history):
            if (
                obs.motion is None
                or obs.motion.track_id != current.track_id
                or obs.motion.segment != current.segment
                or obs.motion.vehicle != current.vehicle
            ):
                break
            if recent and recent[-1].time - obs.time > 0.5:
                break
            recent.append(obs.motion)
        return recent

    def evidence(self, hz):
        window = self.history
        if len(window) < 3:
            return None
        span = window[-1].time - window[0].time
        if span < 0.9 or len(window) < 0.55 * (span * hz + 1):
            return None
        linked = self.linked()
        if len(linked) >= 3 and linked[0].time - linked[-1].time >= 0.45:
            # Moving through the region without a speed or direction discontinuity.
            if all(
                m.speed_h_s > 0.65 and not (m.braking or m.abrupt_turn) for m in linked
            ):
                return None
            # Motion can support a weak visual signal, never create one by itself.
            if max(m.speed_h_s for m in linked[:2]) <= 0.25:
                if any(m.braking for m in linked[1:]):
                    return "braking_stop"
                if any(m.abrupt_turn for m in linked[1:]):
                    return "turn_stop"
        dual = [o.time for o in window if len(o.scores) == 2]
        if len(dual) >= max(3, len(window) / 2) and dual[-1] - dual[0] >= 0.75:
            return "both"
        if span >= 1.5:
            for task, threshold in (("accident", 0.45), ("rollover", 0.20)):
                scores = [o.scores[task] for o in window if task in o.scores]
                if (
                    len(scores) >= max(3, 0.75 * len(window))
                    and median(scores) >= threshold
                ):
                    return task
        return None


REJOIN_IOU = 0.4
REJOIN_SECONDS = 12


class Confirmation:
    def __init__(self, hz):
        if hz < 1:
            raise ValueError("Confirmation requires at least one sample per second")
        self.hz = hz
        self.gap = max(0.8, 1.1 / hz)
        self.tracks = []
        self.events = []
        self.time = -1

    def update(self, time, signals, motions=()):
        if time <= self.time:
            raise ValueError("Frames must be strictly chronological")
        self.time = time
        self.tracks = [t for t in self.tracks if time - t.history[-1].time <= self.gap]
        observations = fuse(time, signals)
        associate(observations, motions)
        pairs = sorted(
            (
                (iou(t.history[-1].box, o.box), i, j)
                for i, t in enumerate(self.tracks)
                for j, o in enumerate(observations)
            ),
            reverse=True,
        )
        matched = {}
        used = set()
        for overlap, i, j in pairs:
            if overlap < 0.3:
                break
            if i not in used and j not in matched:
                matched[j] = self.tracks[i]
                used.add(i)
        for j, o in enumerate(observations):
            track = matched.get(j)
            if track is None:
                track = Track()
                self.tracks.append(track)
            # Retain only the contiguous stationary suffix, not just adjacent overlaps.
            while track.history and (
                time - track.history[0].time > 2.5
                or not stable(track.history[0].box, o.box)
            ):
                track.history.pop(0)
            if track.incident and iou(track.incident.box, o.box) < REJOIN_IOU:
                track.incident = None
            track.history.append(o)
            if track.incident is None:
                evidence = track.evidence(self.hz)
                if not evidence:
                    continue
                prior = next(
                    (
                        e
                        for e in reversed(self.events)
                        if time - e.last <= REJOIN_SECONDS
                        and iou(e.box, o.box) >= REJOIN_IOU
                    ),
                    None,
                )
                if prior:
                    prior.segments += 1
                    track.incident = prior
                else:
                    track.incident = Incident(
                        len(self.events) + 1,
                        track.history[0].time,
                        time,
                        time,
                        o.box,
                        evidence,
                        [],
                        {},
                    )
                    self.events.append(track.incident)
            event = track.incident
            event.last = time
            if event.motion is None:
                linked = track.linked()
                if linked:
                    event.motion = next(
                        (m for m in linked if m.braking or m.abrupt_turn), linked[0]
                    )
            for sample in track.history:
                for task, score in sample.scores.items():
                    event.peaks[task] = max(score, event.peaks.get(task, 0))
            event.tasks = sorted(event.peaks)
